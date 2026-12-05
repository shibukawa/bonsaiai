package llm

// Indexed is a Paged model whose attention layers attend to the keys an indexer of their own
// chooses (Qwen4's sparse attention): the part before such a layer's attention also outputs the
// indexer's queries of the step's tokens, idx_q_N (1, seq, heads, dim, as the host applies them),
// and its raw keys, idx_k_N (1, seq, dim), and the host, which holds the keys of every position,
// narrows the attention's masks to the positions its indexer chooses (decode.Session's
// indexers). Its tensors the host reads are among HostTensors.
type Indexed interface {
	Paged
	// Indexers opens the host's indexers of the layers that have one, by layer, from w (the
	// host's tables, which hold HostTensors).
	Indexers(w Weights) (map[int]Indexer, error)
}

// Indexer is a layer's indexer on the host: the keys of the positions written so far, and the
// choice of the positions a query attends to.
type Indexer interface {
	// Write records the raw keys of rows positions from pos: keys is the program's idx_k_N, fp16,
	// a row a position. Positions past pos+rows keep what they had (written again before a query
	// past them is chosen for).
	Write(keys []byte, pos, rows int)
	// Choose sets keep[k] for each position k < count (count the query's position plus 1) that
	// the query attends to, its queries q one row of the program's idx_q_N (fp16). It reports
	// false, leaving keep alone, when the query attends to every position (within the dense
	// context).
	Choose(q []byte, count int, keep []bool) bool
}

// HostTensors is a model whose host reads tensors besides the tables of its tokens (HostTables):
// small weights its host side computes with (Qwen4's indexers' key norms), written to the host's
// tables with them.
type HostTensors interface {
	HostTensors() []string
}
