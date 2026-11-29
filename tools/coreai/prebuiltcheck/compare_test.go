//go:build darwin

package main

import (
	"strings"
	"testing"
)

// Numbers a prebuilt program and the device's compile round apart are close; noise (other
// objects, labels or counts) is not.
func TestCloseText(t *testing.T) {
	sam := `{"file":"{in}/dog.png","masks":[{"score":0.41135257619522697,"area":158481,"box":[354,254,710,959]}]}`
	sam2 := `{"file":"{in}/dog.png","masks":[{"score":0.41138115005029624,"area":158521,"box":[354,254,710,959]}]}`
	if ok, why := closeText(sam, sam2); !ok || !strings.Contains(why, "within") {
		t.Errorf("EfficientSAM's fp16 rounding: %v, %s", ok, why)
	}
	det := `{"objects":[{"box":[346.5,254,744.2,961.6],"label":"bird","score":0.49},{"box":[344.2,253.2,746.1,964],"label":"dog","score":0.48}]}`
	noise := `{"objects":[{"box":[0,0,1024,1024],"label":"person","score":1},{"box":[0,0,0,1024],"label":"person","score":1},{"box":[0,1024,1024,0],"label":"person","score":1}]}`
	if ok, why := closeText(det, noise); ok {
		t.Errorf("RTMDet's noise taken for close: %s", why)
	}
	if ok, _ := closeText("time,frequency\n0.01,220.5\n", "time,frequency\n0.01,262.0\n"); ok {
		t.Error("another pitch taken for close")
	}
	if ok, _ := closeText("time,frequency\n0.01,220.5\n", "time,frequency\n0.01,220.9\n"); !ok {
		t.Error("a pitch 0.2 % apart not close")
	}
	if ok, _ := closeText("the quick brown fox", "the quick brown box"); ok {
		t.Error("another word taken for close")
	}
}
