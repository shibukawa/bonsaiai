# Runs llama.cpp's convert_hf_to_gguf.py with Qwen3.5's shared-input merges off: attn_qkv and
# attn_gate, ssm_beta and ssm_alpha stay separate tensors, which ggml-hexagon runs faster on the
# HTP (prefill 3637 -> 4793 tokens/s for FrogNano-4B Q4_0; docs/design/qualcomm-hexagon.md).
#
# usage: python convert_nofuse.py LLAMA_CPP_DIR CONVERT_HF_TO_GGUF_ARGS...
import sys

src = sys.argv.pop(1)  # the llama.cpp source at the recipe's commit
sys.path.insert(0, src)
sys.path.insert(0, src + "/gguf-py")  # its gguf package, not one installed
import convert_hf_to_gguf  # noqa: E402
from conversion import qwen  # noqa: E402

for cls in vars(qwen).values():
    if isinstance(cls, type) and getattr(cls, "_SHARED_INPUT_MERGES", None):
        cls._SHARED_INPUT_MERGES = ()
convert_hf_to_gguf.main()
