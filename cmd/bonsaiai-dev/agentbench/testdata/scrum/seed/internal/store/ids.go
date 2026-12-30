package store

// sequence hands out increasing IDs, one counter per kind of record.
type sequence map[string]int64

// Kinds of record, the keys of a sequence.
const (
	kindUser    = "user"
	kindProduct = "product"
	kindItem    = "item"
	kindSprint  = "sprint"
	kindTask    = "task"
	kindComment = "comment"
)

// next returns the next ID of kind, starting from 1.
func (s sequence) next(kind string) int64 {
	s[kind]++
	return s[kind]
}

// atLeast makes sure the IDs of kind handed out from now on are above id.
func (s sequence) atLeast(kind string, id int64) {
	if s[kind] < id {
		s[kind] = id
	}
}
