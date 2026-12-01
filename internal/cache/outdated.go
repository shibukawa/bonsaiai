package cache

// ExportState is a conversion this machine's cache holds (a Core AI export, a Core ML package,
// the pack of a model's experts, a derived checkpoint) and whether this bonsaiai takes it as it is:
// what bonsaiai models outdated lists and bonsaiai models update makes again.
type ExportState struct {
	Model string `json:"model"`
	Kind  string `json:"kind"` // the entry's kind: coreai, coreml, experts, derived
	Path  string `json:"path"` // its folder
	Bytes int64  `json:"bytes"`
	// State is current (taken as it is), outdated (this bonsaiai makes or fetches another in its
	// place) or unknown (made here without an entry.json, or of a model the definitions do not
	// have: not judged).
	State string `json:"state"`
	// Have and Want are the versions of the conversion here and of the one this bonsaiai takes
	// (0: no version, the recipe's key alone); Why says what differs.
	Have int    `json:"have"`
	Want int    `json:"want"`
	Why  string `json:"why,omitempty"`
	// InSources, of an outdated one, says a source holds the conversion this bonsaiai takes: an
	// update takes it from there, else only a builder (a source written back to) makes it.
	InSources bool `json:"in_sources,omitempty"`
}

// The states of ExportState.State.
const (
	ExportCurrent  = "current"
	ExportOutdated = "outdated"
	ExportUnknown  = "unknown"
)
