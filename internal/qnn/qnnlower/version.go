package qnnlower

// FormatVersion counts the changes to how a Core ML program is lowered to a QNN graph that make
// another context binary of the same program: part of the key of the prebuilt contexts in the
// sources (internal/chat's qnn-ARCH), raised by hand. It is built on every architecture (the rest
// of the package is arm64's): internal/chat keys the prebuilt contexts with it on every machine.
// 2: int8 linears on 16 bit activations (RangesFile), gated MLPs on integers through, sums of
// shifted taps as DepthWiseConv2d.
const FormatVersion = 2

// ImageRulesVersion counts the changes to the rules only an image model's programs take (rowsForm,
// convLinear, findAbsScaled, copyInput, the operations of image.go): a context built with them
// records it (Meta.ImageRules), and one of another version is built again (internal/backend/qnn),
// where FormatVersion would build every model's again, the language models' packages too, whose
// programs the rules leave as they were (TestImageRulesLeaveOthers).
// 1: Anima on the Hexagon NPU (2026-12-03). 2: a head norm's weight in its RmsNorm's gamma, the
// RoPE's turned halves as a 1 x 1 Conv2d (findHeadRules). (Linears of 8 bit activations were tried
// as 3 and 4 and taken out: docs/design/qualcomm.md section 11; their contexts are built again.)
// 3: bonsaiai-image's recognition models faster (section 13): erf and clip in the rows' form, the
// rows' form of a prime number of rows as 1 x R, an average pool of windows apart as a mean, the
// scores' scale on the queries, PreciseActivations' SiLU in four operations (2026-12-06).
const ImageRulesVersion = 3
