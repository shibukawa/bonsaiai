package bonsaiai

import (
	"github.com/shibukawa/bonsaiai/internal/backend"
	"github.com/shibukawa/bonsaiai/internal/backend/qnn"
)

// QNN (Qualcomm's Hexagon NPU) runs on Windows on Arm: the Hexagon NPU Runtime Driver is the
// Snapdragon NPU driver's there.
func init() {
	backend.Register(qnn.Provider{})
}
