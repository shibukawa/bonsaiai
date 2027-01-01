//go:build llamacpp35500

package chat

// ggmlDraftGrowRows is the rows a check of the prompt's drafts starts from on ggml's models whose
// checks read more (draftGrow), on a ggml-hexagon with the fix of
// https://github.com/ggml-org/llama.cpp/issues/35500.
//
// History: hexagon 2.0's refactor (llama.cpp #32582) left HVX's matmuls of 2 to 16 rows
// (hvx_mm_2d_tiled, hvx_mm_nx_2d_tiled) waiting for each weight tile's DMA before computing it,
// so on GenieX v0.13.0's bundle (llama.cpp 56354d9) a check of 2 / 3 / 4 rows costs 1.31 / 1.54 /
// 1.69 steps on LFM3 (v81), and the checks start at 8 rows (ggml_draftgrow.go). #35500 (lyy26299,
// 2026-12-22) reports it with the fix of keeping n_prefetch tiles in flight; we added our v81
// numbers there and left the PR to its author (no duplicate PRs). GenieX v0.14.0 (llama.cpp
// 223a76a1f) still lacks it: its step is faster, but 2 / 4 rows cost 1.37 / 1.95 of it on LFM3.
// With the same fix (tools/ggml/hexpatch, a test-signed library) 2 / 3 / 4 rows cost
// 1.03 / 1.12 / 1.21 steps, and
// replays of 400 tokens priced at its rows' costs (tokens/s, checks to 32 rows after one that kept
// all its drafts):
//
//	                    start at 2   at 4    at 8   stepping
//	LFM3 summary            66.1     66.7    54.2     62.1
//	Gemma 4 summary         50.3     48.2    43.1     37.9
//	FrogNano summary        46.9     38.6    32.8     34.8
//	FrogNano generation     36.4     33.8    29.7     34.8
//	Gemma 4 edit           395.1    340.9   395.2     37.9
//
// Build with -tags llamacpp35500 only against such a library (BONSAIAI_GGML_LIB): on the bundle,
// checks of 2 rows cost more than they keep.
//
// When upstream has it: once the fix is merged and a GenieX release ships a llama.cpp with it,
// pin that bundle (tools/ggml/bundle) and check on it, without the patch, that 2 to 4 rows cost
// little more than a step (go test ./internal/llm/ggmldec -run 'RowCost$', BONSAIAI_TEST_*: see
// rowcost_test.go; LFM3 2 rows about 1.0 step, not 1.3). Then drop this file's build tag, delete
// ggml_draftgrow.go and tools/ggml/hexpatch, and remove the tag elsewhere
// (grep -rn llamacpp35500).
const ggmlDraftGrowRows = 2
