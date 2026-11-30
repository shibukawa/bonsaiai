package coreai

// What a plan asks of a program before it loads it (chat.ExportParts, ai.Plan's parts): whether
// its first load here compiles it, read alone, nothing compiled nor loaded (2026-12-01).

// Compiled reports whether the program at dir (an .aimodel) is compiled for this machine
// already: Core AI's cache holds its entry for this executable (hasEntry, the cache keyed by its
// main.hash; 1 to 20 ms), so that its load takes seconds rather than the Neural Engine
// compiler's minutes. false when Core AI is not here. It does not tell whether aned still holds
// the code (docs/design/apple-coreai.md): such a load finishes again, still far short of a
// compile.
func Compiled(dir string) bool {
	if load() != nil {
		return false
	}
	kind := int32(kindNeuralEngine)
	if OnCPU() {
		kind = kindCPU
	}
	return hasEntry(dir, kind)
}

// PrebuiltOff reports whether PrebuiltEnv turns the prebuilt programs off.
func PrebuiltOff() bool { return prebuiltOff() }
