package store

import (
	"slices"

	"example.com/scrum/internal/model"
)

// cloneItem returns a copy of it that shares no memory with it.
func cloneItem(it model.Item) model.Item {
	it.Labels = append([]string{}, it.Labels...)
	return it
}

// sortedValues returns the values of m that keep says to, in the order of their IDs. A nil
// keep keeps them all.
func sortedValues[T any](m map[int64]T, keep func(T) bool) []T {
	ids := make([]int64, 0, len(m))
	for id, v := range m {
		if keep == nil || keep(v) {
			ids = append(ids, id)
		}
	}
	slices.Sort(ids)
	out := make([]T, 0, len(ids))
	for _, id := range ids {
		out = append(out, m[id])
	}
	return out
}
