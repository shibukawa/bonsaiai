package paged

// The host's merge of the attention programs' outputs over a cache's chunks, which only a run
// does (internal/llm/decode): model-recipes.yaml leaves this file out of the exports' CodeHash
// (!internal/llm/paged/merge.go), as no program is written by it.

import "math"

// Merge combines the outputs of the program over the chunks of a cache into the attention over
// all of them, in float32: the softmax over every key is each chunk's own, weighted by its sum
// of exps from the largest score seen so far (the merge of Flash-Decoding, online, so that a
// chunk's outputs can be dropped once added).
type Merge struct {
	rows, dim int
	acc       []float32 // rows × dim: the sum of the chunks' outputs, each times its weight
	top, sum  []float32 // per row: the largest score so far, and the weights' sum from it
}

// NewMerge returns an empty merge of rows rows (heads × tokens, as o is laid out) of dim values.
func NewMerge(rows, dim int) *Merge {
	c := &Merge{rows: rows, dim: dim, acc: make([]float32, rows*dim), top: make([]float32, rows), sum: make([]float32, rows)}
	c.Reset()
	return c
}

// Reset empties the merge for the next layer or step.
func (c *Merge) Reset() {
	clear(c.acc)
	clear(c.sum)
	for i := range c.top {
		c.top[i] = float32(math.Inf(-1))
	}
}

// Add adds a chunk: o (rows × dim) normalized over the chunk, m and l (rows) its largest scores
// and sums of exps from them. A row whose keys are all masked in the chunk has a score near the
// mask's -1e4 and weighs nothing next to a chunk where it sees keys.
func (c *Merge) Add(o, m, l []float32) {
	for r := 0; r < c.rows; r++ {
		if l[r] <= 0 {
			continue
		}
		mj := m[r]
		if mj > c.top[r] {
			if c.sum[r] > 0 {
				f := float32(math.Exp(float64(c.top[r] - mj)))
				c.sum[r] *= f
				row := c.acc[r*c.dim : (r+1)*c.dim]
				for i := range row {
					row[i] *= f
				}
			}
			c.top[r] = mj
		}
		w := l[r] * float32(math.Exp(float64(mj-c.top[r])))
		c.sum[r] += w
		row, oj := c.acc[r*c.dim:(r+1)*c.dim], o[r*c.dim:(r+1)*c.dim]
		for i := range row {
			row[i] += w * oj[i]
		}
	}
}

// AddSink adds each head's sink (gpt-oss): a logit the softmax takes besides the keys', which
// weighs and adds no value, as a chunk of score sinks[head] and sum of exps 1 whose output is
// zero. The rows are heads × tokens, a head's tokens together.
func (c *Merge) AddSink(sinks []float32, tokens int) {
	for r := 0; r < c.rows; r++ {
		mj := sinks[r/tokens]
		if mj > c.top[r] {
			if c.sum[r] > 0 {
				f := float32(math.Exp(float64(c.top[r] - mj)))
				c.sum[r] *= f
				row := c.acc[r*c.dim : (r+1)*c.dim]
				for i := range row {
					row[i] *= f
				}
			}
			c.top[r] = mj
		}
		c.sum[r] += float32(math.Exp(float64(mj - c.top[r])))
	}
}

// Result writes the merged attention, rows × dim, into out.
func (c *Merge) Result(out []float32) {
	for r := 0; r < c.rows; r++ {
		inv := float32(0)
		if c.sum[r] > 0 {
			inv = 1 / c.sum[r]
		}
		for i := 0; i < c.dim; i++ {
			out[r*c.dim+i] = c.acc[r*c.dim+i] * inv
		}
	}
}

// Norm writes each row's log of its sum of exps over the chunks added, log(sum) + top, into out
// (rows), and -Inf for a row that saw nothing.
func (c *Merge) Norm(out []float32) {
	for r := range c.rows {
		if c.sum[r] > 0 {
			out[r] = c.top[r] + float32(math.Log(float64(c.sum[r])))
		} else {
			out[r] = float32(math.Inf(-1))
		}
	}
}

// Sub takes out a chunk added before, or a part of what was added (the summaries of the buckets
// read exactly, which the attention over all the summaries counted too): its o, m and l as Add
// takes them. What remains of a row is not let below nothing, which only the rounding of fp16
// could make it.
func (c *Merge) Sub(o, m, l []float32) {
	for r := 0; r < c.rows; r++ {
		if l[r] <= 0 || c.sum[r] <= 0 {
			continue
		}
		w := l[r] * float32(math.Exp(float64(m[r]-c.top[r])))
		row, oj := c.acc[r*c.dim:(r+1)*c.dim], o[r*c.dim:(r+1)*c.dim]
		if w >= c.sum[r] {
			c.sum[r] = 0
			clear(row)
			continue
		}
		c.sum[r] -= w
		for i := range row {
			row[i] -= w * oj[i]
		}
	}
}

// AddMerge adds what another merge of the same rows holds, as if its chunks had been added here.
func (c *Merge) AddMerge(o *Merge) {
	for r := 0; r < c.rows; r++ {
		if o.sum[r] <= 0 {
			continue
		}
		mj := o.top[r]
		if mj > c.top[r] {
			if c.sum[r] > 0 {
				f := float32(math.Exp(float64(c.top[r] - mj)))
				c.sum[r] *= f
				row := c.acc[r*c.dim : (r+1)*c.dim]
				for i := range row {
					row[i] *= f
				}
			}
			c.top[r] = mj
		}
		f := float32(math.Exp(float64(mj - c.top[r])))
		c.sum[r] += o.sum[r] * f
		row, oj := c.acc[r*c.dim:(r+1)*c.dim], o.acc[r*c.dim:(r+1)*c.dim]
		for i := range row {
			row[i] += f * oj[i]
		}
	}
}
