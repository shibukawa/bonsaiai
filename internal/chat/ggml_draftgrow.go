//go:build !llamacpp35500

package chat

// ggmlDraftGrowRows is the rows a check of the prompt's drafts starts from on ggml's models whose
// checks read more (draftGrow), on GenieX's bundle as pinned (tools/ggml/bundle, llama.cpp
// 56354d9): there a check of 2 to 4 rows costs 1.3 to 1.7 steps (HVX waits for each weight tile's
// DMA), 8 rows (FP16 HMX) about as much as 4, so checks start at 8.
//
// ggml_draftgrow_llamacpp35500.go is the value for a library with the fix of
// https://github.com/ggml-org/llama.cpp/issues/35500; when the pinned bundle has it, that file
// replaces this one (see there, and tools/ggml/hexpatch/README.md).
const ggmlDraftGrowRows = 8
