// gemma4-q41-gold: AMD FastFlowLM's q4nx Q4_1 packing (its dev kit's
// FLM_Xclbin/Gemma4/fused_prefill/host/cpu_q4_1.hpp q4_1_quantize_pack, MIT) on a fixed 64 x 512
// matrix: the matrix (f32), its packed bytes and the values the kernel rebuilds (bf16), into
// q41.bin, for internal/llm/flmdec's packQ41 (testdata/g4_q41.bin.gz).
//
//   g++ -std=c++20 -I FLM_Xclbin/Gemma4/fused_prefill/host -I FLM_Xclbin/Gemma4/fused_prefill/kernel \
//     -I FLM_Xclbin/host_common -I $XRT_INCLUDE -I FLM_DLL/include gemma4-q41-gold.cpp
#include <cassert>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>
#include "cpu_q4_1.hpp"
int main() {
    const int rows = 64, cols = 512;
    std::mt19937 g(1);
    std::normal_distribution<float> n(0, 0.05f);
    std::vector<bf16> w(rows * cols);
    std::vector<float> wf(rows * cols);
    for (int i = 0; i < rows * cols; i++) { w[i] = bf16(n(g) + (i % 97 == 0 ? 0.5f : 0)); wf[i] = (float)w[i]; }
    std::vector<u8> out(rows * cols * 5 / 8);
    std::vector<bf16> deq(rows * cols);
    q4_1_quantize_pack(out.data(), deq.data(), w.data(), rows, cols);
    std::ofstream f("q41.bin", std::ios::binary);
    f.write((char*)wf.data(), wf.size() * 4);
    f.write((char*)out.data(), out.size());
    f.write((char*)deq.data(), deq.size() * 2);
}
