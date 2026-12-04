package qnn

import devenv "github.com/shibukawa/bonsaiai/internal/dev"

// DefaultOpt is the HTP compiler's optimization level of the graphs QNN builds: 3, the most (the
// 16 bit integer linears and gated MLPs of int8 weights run 1.3 to 2 times faster than at the
// driver's own, docs/design/performance.md). A package made here (Prebuild) and a model compiled on
// a user's machine take the same, so a prebuilt package is what the machine would compile.
const DefaultOpt = 3

// OptLevel is the optimization level the graphs are compiled at: BONSAIAI_DEV=qnn.opt=N, else
// DefaultOpt (0: the driver's own).
func OptLevel() int { return devenv.Int("qnn.opt", DefaultOpt) }
