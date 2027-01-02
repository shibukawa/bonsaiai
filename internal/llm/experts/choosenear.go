package experts

import (
	"math"
	"sort"
)

// Swap is how a row's choice of experts goes for ones in memory (ChooseNear): up to Experts of
// its lowest chosen experts not in memory, each for the best in memory of the next Look (0: 4)
// whose key is within Margin (0: 0.05), in calls of at most Rows rows (0: 1, generation alone).
// Experts 0 is none. models.yaml's experts_swap; BONSAIAI_DEV's moe.swap, moe.swap-look,
// moe.swap-margin and moe.swap-rows are over it.
type Swap struct {
	Experts int     `yaml:"experts"`
	Look    int     `yaml:"look"`
	Margin  float64 `yaml:"margin"`
	Rows    int     `yaml:"rows"`
}

// Defaults is s with its zero fields at their defaults.
func (s Swap) Defaults() Swap {
	if s.Look == 0 {
		s.Look = 4
	}
	if s.Margin == 0 {
		s.Margin = 0.05
	}
	if s.Rows == 0 {
		s.Rows = 1
	}
	return s
}

// ChooseNear is Choose, then up to swaps of the lowest chosen experts that ok rejects (an expert
// not in memory) go for the best one ok takes of the next look in order, if its key (score and
// bias) is at least the rejected one's less margin. The weights are the chosen experts' scores as
// Choose weighs them. It returns how many experts it swapped. The host's run alone uses it (Swap):
// the exports do not change with it (model-recipes.yaml leaves this file
// out of their code).
func (r Routing) ChooseNear(logits, bias []float32, idx []int, w []float32, ok func(int) bool, swaps, look int, margin float32) int {
	score, key, order := r.rank(logits, bias)
	k := len(idx)
	copy(idx, order[:k])
	n := 0
	next := k
	for j := k - 1; j >= 0 && j >= k-swaps; j-- {
		e := idx[j]
		if ok(e) {
			continue
		}
		for c := next; c < min(k+look, len(order)); c++ {
			if key[order[c]] < key[e]-margin {
				break
			}
			if ok(order[c]) {
				idx[j] = order[c]
				next = c + 1
				n++
				break
			}
		}
	}
	r.weigh(score, idx, w)
	return n
}

// rank is the experts' scores, the keys they are chosen by and the experts in the keys' order,
// as Choose makes them.
func (r Routing) rank(logits, bias []float32) (score, key []float32, order []int) {
	n := len(logits)
	score = make([]float32, n)
	switch r.Score {
	case "softmax":
		m := float32(math.Inf(-1))
		for _, v := range logits {
			m = max(m, v)
		}
		var sum float32
		for e, v := range logits {
			score[e] = float32(math.Exp(float64(v - m)))
			sum += score[e]
		}
		for e := range score {
			score[e] /= sum
		}
	default:
		for e, v := range logits {
			score[e] = 1 / (1 + float32(math.Exp(float64(-v))))
		}
	}
	order = make([]int, n)
	for e := range order {
		order[e] = e
	}
	key = score
	if bias != nil {
		key = make([]float32, n)
		for e := range key {
			key[e] = score[e] + bias[e]
		}
	}
	sort.SliceStable(order, func(a, b int) bool { return key[order[a]] > key[order[b]] })
	return score, key, order
}

// weigh writes the weights of the experts idx from their scores into w, as Choose does.
func (r Routing) weigh(score []float32, idx []int, w []float32) {
	var sum float32
	for j, e := range idx {
		w[j] = score[e]
		sum += w[j]
	}
	for j := range w {
		if r.Norm {
			w[j] /= sum + 1e-6
		}
		if r.Scale != 0 {
			w[j] *= float32(r.Scale)
		}
	}
}
