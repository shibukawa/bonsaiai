// gemma4-pre-gold: the instruction sequences of AMD FastFlowLM's fused Gemma 4 prefill overlay
// (its dev kit's FLM_Xclbin/Gemma4/fused_prefill, MIT: the Q4_1 dequant + matmul on columns 1-6,
// the full and the sliding attention on columns 0 and 7), written by its own generators
// (host/seq_gen.hpp gen_dequant_mm_512, gen_attn_column), and its bf16 weight packing
// (host/bf16_pack.hpp), for internal/llm/flmdec's Go port (g4preseq.go) to be checked against word
// for word.
//
//   gemma4-pre-gold OUT.bin
//
// OUT.bin is the cases in turn, each [u32 name length][name][u32 words][words]. Built against the
// dev kit's sources (tools/amd/flm/build.sh gemma4-pre-gold).
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "seq_gen.hpp"
#include "bf16_pack.hpp"

static std::vector<uint32_t> words(npu_sequence& seq, const std::string& tmp) {
    seq.write_out_sequence(tmp);
    std::ifstream f(tmp, std::ios::binary | std::ios::ate);
    std::vector<uint32_t> w((size_t)f.tellg() / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(w.data()), w.size() * 4);
    std::remove(tmp.c_str());
    return w;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "gemma4-pre-gold OUT.bin\n";
        return 2;
    }
    std::ofstream out_file(argv[1], std::ios::binary);
    const std::string tmp = std::string(argv[1]) + ".tmp";
    auto put = [&](const std::string& name, const std::vector<uint32_t>& w) {
        uint32_t n = name.size(), nw = w.size();
        out_file.write(reinterpret_cast<const char*>(&n), 4).write(name.data(), n);
        out_file.write(reinterpret_cast<const char*>(&nw), 4).write(reinterpret_cast<const char*>(w.data()), nw * 4);
    };
    auto emit = [&](const std::string& name, auto&& make) {
        npu_sequence seq(device_npu2, false);
        seq.clear_cmds();
        make(&seq);
        put(name, words(seq, tmp));
    };
    struct mm { uint32_t L, Din, Dout; size_t w, y; int act; bool bf; };
    const mm mms[] = {
        {128, 2560, 3072, 0, 0, 0, false},
        {256, 2560, 6144, 5120, 0, 0, false},
        {512, 2048, 2560, 40960, 2560 * 512, 0, false},
        {128, 4096, 2560, 0, 0, 0, false},
        {256, 2560, 20480, 0, 0, 0, false},
        {128, 10240, 2560, 1024, 0, 0, false},
        {128, 2560, 512, 0, 0, 2, false},
        {256, 2560, 10752, 0, 0, 0, true},
        {128, 256, 2560, 4096, 0, 0, true},
        {128, 2560, 384, 0, 0, 2, true},
    };
    for (const mm& m : mms) {
        emit("mm " + std::to_string(m.L) + " " + std::to_string(m.Din) + " " + std::to_string(m.Dout) + " " +
             std::to_string(m.w) + " " + std::to_string(m.y) + " " + std::to_string(m.act) + " " + std::to_string(m.bf),
             [&](npu_sequence* s) { gen_dequant_mm_512(s, m.L, m.Din, m.Dout, m.w, m.y, m.act, m.bf); });
    }
    struct at { int full; uint32_t b, e; int win, heads, nd, kv; size_t kvsize; };
    const at ats[] = {
        {1, 0, 128, 128, 8, 1, 0, 2 * 4096 * 512},
        {1, 96, 640, 1 << 20, 8, 2, 1, 2 * 8208 * 1024},
        {0, 0, 128, 512, 8, 1, 0, 2 * 4096 * 256},
        {0, 64, 1088, 512, 4, 2, 1, 2 * 8208 * 512},
        {0, 640, 1152, 512, 8, 2, 0, 2 * 8208 * 512},
    };
    for (const at& a : ats) {
        emit("attn " + std::to_string(a.full) + " " + std::to_string(a.b) + " " + std::to_string(a.e) + " " + std::to_string(a.win) +
             " " + std::to_string(a.heads) + " " + std::to_string(a.nd) + " " + std::to_string(a.kv) + " " + std::to_string(a.kvsize),
             [&](npu_sequence* s) { gen_attn_column(s, a.full ? attn_full_cfg : attn_swa_cfg, a.b, a.e, a.win, a.heads, a.nd, a.kv, a.kvsize); });
    }
    // bf16_pack of a 128 x 512 matrix: the matrix (bf16), then its packing
    {
        const int N = 128, K = 512;
        std::mt19937 g(3);
        std::normal_distribution<float> n(0, 0.05f);
        std::vector<bf16> w(N * K);
        for (auto& v : w) v = bf16(n(g));
        std::vector<bf16> p(bf16_pack::packed_bytes(N, K) / 2);
        bf16_pack::pack(p.data(), w.data(), N, K);
        std::vector<uint32_t> ww((w.size() + p.size()) / 2);
        std::memcpy(ww.data(), w.data(), w.size() * 2);
        std::memcpy((char*)ww.data() + w.size() * 2, p.data(), p.size() * 2);
        put("bf16_pack 128 512", ww);
    }
    return 0;
}
