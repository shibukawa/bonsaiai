package qnnlower_test

import (
	"os"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// TestOpList lists a program's operations that make a value (BONSAIAI_TEST_QNN_PROGRAM), numbered
// as qnnlower.CutOps counts them.
func TestOpList(t *testing.T) {
	path := os.Getenv("BONSAIAI_TEST_QNN_PROGRAM")
	if path == "" {
		t.Skip("BONSAIAI_TEST_QNN_PROGRAM not set")
	}
	m, err := mlpackage.ReadModel(path)
	if err != nil {
		t.Fatal(err)
	}
	fn := m.GetMlProgram().GetFunctions()["main"]
	n := 0
	for _, op := range fn.GetBlockSpecializations()[fn.GetOpset()].GetOperations() {
		if op.GetType() == "const" || op.GetType() == "constexpr_blockwise_shift_scale" {
			continue
		}
		n++
		var sh []int64
		for _, d := range op.GetOutputs()[0].GetType().GetTensorType().GetDimensions() {
			sh = append(sh, int64(d.GetConstant().GetSize()))
		}
		var ins []string
		for k, a := range op.GetInputs() {
			if len(a.GetArguments()) == 1 && a.GetArguments()[0].GetName() != "" {
				ins = append(ins, k+"="+a.GetArguments()[0].GetName())
			}
		}
		t.Logf("%4d %-16s %-22s %v %v", n, op.GetType(), op.GetOutputs()[0].GetName(), sh, ins)
	}
}
