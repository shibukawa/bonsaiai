// gemma4-mm-gold: the instruction sequences of AMD FastFlowLM's 8-column Q4_1 prefill GEMM
// (its dev kit's FLM_Xclbin/dequant_mm_Q4_1_bfp16, MIT, built for GEMMA4_E4B), written by its own
// generator (host/seq_gen.hpp gen_dequant_mm_512), and its packing of X as bfp16ebs8 tiles
// (host/host.cpp pack_x_bfp, copied: it is static there), for internal/llm/flmdec's Go port
// (g4mmseq.go) to be checked against word for word.
//
//   gemma4-mm-gold OUT.bin
//
// OUT.bin is the cases in turn, each [u32 name length][name][u32 words][words].
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "seq_gen.hpp"

static void bfp16_block8(const float* v, uint8_t* out9) {
    unsigned max_exp = 0;
    for (int e = 0; e < 8; e++) {
        unsigned bits; memcpy(&bits, v + e, 4);
        max_exp = std::max(max_exp, (bits >> 23) & 0xFFu);
    }
    out9[0] = (uint8_t)max_exp;
    for (int e = 0; e < 8; e++) {
        unsigned bits; memcpy(&bits, v + e, 4);
        const unsigned sign = bits & 0x80000000u;
        const unsigned exp = (bits >> 23) & 0xFFu;
        unsigned mant = bits & 0x007FFFFFu;
        if (exp) mant |= 0x00800000u;
        mant = sign ? ~mant + 1 : mant;
        int8_t q = (int8_t)(mant >> (23 - 7 + 1));
        q = (max_exp - exp >= 32) ? (int8_t)(sign ? 0xFF : 0x00) : (int8_t)(q >> (max_exp - exp));
        out9[1 + e] = (uint8_t)q;
    }
}

static void pack_x_bfp(uint8_t* out, const bf16* x, size_t rows_valid, size_t rows_padded, size_t K) {
    const size_t slab_bytes = 128 * 512 * 9 / 8;
    for (size_t blk = 0; blk < rows_padded / 128; blk++)
    for (size_t slab = 0; slab < K / 512; slab++) {
        uint8_t* p = out + (blk * (K / 512) + slab) * slab_bytes;
        for (int j = 0; j < 2; j++) for (int i = 0; i < 8; i++) for (int v = 0; v < 2; v++)
        for (int kt = 0; kt < 16; kt++) for (int z = 0; z < 2; z++) {
            const size_t r0 = blk * 128 + i * 16 + z * 8;
            const size_t k0 = slab * 512 + j * 256 + v * 128 + kt * 8;
            for (int r = 0; r < 8; r++) {
                float vals[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (r0 + r < rows_valid) for (int e = 0; e < 8; e++) vals[e] = (float)x[(r0 + r) * K + k0 + e];
                bfp16_block8(vals, p); p += 9;
            }
        }
    }
}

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
        std::cerr << "gemma4-mm-gold OUT.bin\n";
        return 2;
    }
    std::ofstream out_file(argv[1], std::ios::binary);
    const std::string tmp = std::string(argv[1]) + ".tmp";
    auto put = [&](const std::string& name, const std::vector<uint32_t>& w) {
        uint32_t n = name.size(), nw = w.size();
        out_file.write(reinterpret_cast<const char*>(&n), 4).write(name.data(), n);
        out_file.write(reinterpret_cast<const char*>(&nw), 4).write(reinterpret_cast<const char*>(w.data()), nw * 4);
    };
    struct mm { uint32_t L, Din, Dout; size_t w, y; int act; };
    const mm mms[] = {
        {512, 2560, 3072, 0, 0, 0}, {1024, 2560, 6144, 5120, 0, 0}, {512, 2048, 2560, 40960, 2560 * 512, 0},
        {512, 4096, 2560, 0, 0, 0}, {1024, 2560, 10240, 0, 0, 2}, {512, 10240, 2560, 1024, 0, 0},
    };
    for (const mm& m : mms) {
        npu_sequence seq(device_npu2, false);
        seq.clear_cmds();
        gen_dequant_mm_512(&seq, m.L, m.Din, m.Dout, m.w, m.y, m.act);
        put("mm " + std::to_string(m.L) + " " + std::to_string(m.Din) + " " + std::to_string(m.Dout) + " " +
                std::to_string(m.w) + " " + std::to_string(m.y) + " " + std::to_string(m.act), words(seq, tmp));
    }
    // pack_x_bfp of 200 valid rows of 1024 padded to 256: x (bf16), then the packing
    {
        const int R = 200, Rp = 256, K = 1024;
        std::mt19937 g(5);
        std::normal_distribution<float> n(0, 1.5f);
        std::vector<bf16> x(R * K);
        for (size_t i = 0; i < x.size(); i++) x[i] = bf16(n(g) * (i % 61 == 0 ? 40.f : 1.f));
        std::vector<uint8_t> p((size_t)Rp * K * 9 / 8);
        pack_x_bfp(p.data(), x.data(), R, Rp, K);
        std::vector<uint32_t> w((x.size() * 2 + p.size() + 3) / 4);
        std::memcpy(w.data(), x.data(), x.size() * 2);
        std::memcpy((char*)w.data() + x.size() * 2, p.data(), p.size());
        put("pack_x_bfp 200 256 1024", w);
    }
    return 0;
}
