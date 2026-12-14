package segment

import (
	"context"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
)

// TestGGMLAgainstEvaluator writes the encoder of BONSAIAI_TEST_ESAM_ENCODER (efficientsam_*_
// encoder.onnx) as a GGUF into a temporary folder and embeds a picture with it on HTP0 and with
// bonsaiai's evaluator of the ONNX file (OpenCPU, no ONNX Runtime): the embeddings' cosine and
// the times. BONSAIAI_TEST_ESAM_DECODER is the decoder's ONNX file.
func TestGGMLAgainstEvaluator(t *testing.T) {
	enc, dec := os.Getenv("BONSAIAI_TEST_ESAM_ENCODER"), os.Getenv("BONSAIAI_TEST_ESAM_DECODER")
	if enc == "" || dec == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_ESAM_ENCODER, BONSAIAI_TEST_ESAM_DECODER or " + ggml.EnvDir + " not set")
	}
	dir := t.TempDir()
	t0 := time.Now()
	if err := ggmldec.WriteEfficientSAMGGUF(enc, filepath.Join(dir, GGMLFile)); err != nil {
		t.Fatal(err)
	}
	t.Logf("written in %v", time.Since(t0))
	f, err := os.Open(filepath.Join("..", "..", "..", "tools", "coreai", "prebuiltcheck", "testdata", "dog.png"))
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	g, err := OpenGGML(ctx, dir, dec)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	var eg *Embedding
	for i := range 3 {
		t0 := time.Now()
		if eg, err = g.Embed(ctx, img); err != nil {
			t.Fatal(err)
		}
		t.Logf("ggml run %d: %v (encoder %v)", i, time.Since(t0), g.Times[1])
	}
	c, err := OpenCPU(enc, dec, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	t0 = time.Now()
	ec, err := c.Embed(ctx, img)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s: %v", c.Where(), time.Since(t0))
	var ab, aa, bb float64
	for i := range ec.T.F {
		a, b := ec.T.F[i], eg.T.F[i]
		ab, aa, bb = ab+a*b, aa+a*a, bb+b*b
	}
	cs := ab / math.Sqrt(aa*bb)
	t.Logf("embedding cosine %.5f", cs)
	if cs < 0.99 {
		t.Errorf("the embeddings differ")
	}
}
