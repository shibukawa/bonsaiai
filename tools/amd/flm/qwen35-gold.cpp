// qwen35-gold: the instruction sequences AMD FastFlowLM's own engine (its dev kit's
// FLM_DLL/detail/qwen3_5vl_npu/qwen3_5vl_npu_sequence.cpp, MIT) writes for the Qwen3.5-4B decode
// overlay (FLM_Xclbin/Qwen3_5/qwen3_5_decoding) and the q4_k lm_head, for internal/llm/flmdec's Go
// port to be checked against word for word.
//
//   qwen35-gold CONFIG.json MAX_L OUT.bin
//
// CONFIG.json is a Qwen3.5 release's config.json (its text_config read). OUT.bin is the cases in
// turn, each [u32 name length][name][u32 words][words]: set_context and the attention layer for L
// of 1, 2, 17 and 100, the first linear layer, a linear layer, the q4_k lm_head. Built by
// tools/amd/flm/build.sh qwen35-gold.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "qwen3_5vl_npu_sequence.hpp"
#include "qwen3_5vl_acc16.hpp"
#include "npu_sequences/GateDeltaNetPrefillRuntimeSequence.hpp"
#include "verify/gdn_sequence.hpp"
#include "verify/attn_sequence.hpp"
#include "speculate/dflash2_q4nx_file.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>

// LM_Config::from_pretrained is FastFlowLM's (not in the dev kit): the config's text model is
// enough for the sequences
void LM_Config::from_pretrained(std::string path) {
    std::ifstream f(path);
    nlohmann::json j = nlohmann::json::parse(f);
    this->_json_config = j.contains("text_config") ? j["text_config"] : j;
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

// the DFlash2 drafter's matrices on the verify overlay's draft app (speculate/dflash2_matmul.cpp's add() geometry
// and its run()/run_q4k()/attn_ctx() stream loops, copied: they build their sequences inside XRT runs)
namespace df {
constexpr int UNIT = 4736, X_OFF = 128, YU = 96, NCH = 16, KMAX = 3072;
const npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
npu_it_channel chn(int r) { return r ? it_channel_1 : it_channel_0; }
constexpr int A_HDRU = 2, A_KU = 64 + 4 * 32, A_LU = 16 * A_HDRU + 8 * A_KU, A_YU = 65;
constexpr size_t a_kv_unit(int layer, int kv, int u) { return (size_t)layer * A_LU + 16 * A_HDRU + (size_t)kv * A_KU + u; }
constexpr size_t a_hdr_unit(int layer, int c) { return (size_t)layer * A_LU + (size_t)c * A_HDRU; }
struct matrix {
    int N = 0, K = 0, nsl = 0, ks = 0, ncb = 0, npc = 0, hdr = 0;
    size_t off = 0, ch_bytes = 0, y_units = 0;
    bool q4k = false;
    int G = 0;
    std::vector<int> k0, kc, cs, g0, ng, hdru;
    std::vector<size_t> woff, wlen, xoff;
    std::vector<std::array<int, 3>> xv;
};
struct geo {
    std::vector<matrix> m;
    size_t wt_bytes = 0, io_bytes = 0, x_bytes = 0, x_base = 0;
    int add(int N, int K, bool q4k) {
        matrix mx;
        mx.K = K;
        mx.N = N;
        if (q4k) {
            mx.q4k = true;
            const int ncbt = K / 256;
            mx.nsl = 1;
            while ((ncbt + mx.nsl - 1) / mx.nsl > KMAX / 256) mx.nsl *= 2;
            for (int sl = 0, c0 = 0; sl < mx.nsl; sl++) {
                const int n = ncbt / mx.nsl + (sl < ncbt % mx.nsl);
                mx.k0.push_back(256 * c0);
                mx.kc.push_back(256 * n);
                mx.hdru.push_back((X_OFF + 256 * n * 16 + UNIT - 1) / UNIT);
                c0 += n;
            }
            mx.G = (mx.N / 32 + 2) / 3;
            const int cps = NCH / mx.nsl;
            size_t w = 0, ymax = 0;
            for (int c = 0; c < NCH; c++) {
                const int sl = c / cps, i = c % cps;
                const int a = mx.G * i / cps, b = mx.G * (i + 1) / cps;
                mx.cs.push_back(sl);
                mx.g0.push_back(a);
                mx.ng.push_back(b - a);
                mx.woff.push_back(w);
                mx.wlen.push_back((size_t)(b - a) * (mx.kc[sl] / 256) * 3 * UNIT);
                w += mx.wlen.back();
                ymax = std::max(ymax, (size_t)(b - a) * 8);
            }
            size_t xo = 0;
            for (int c = 0; c < NCH; c++) {
                auto it = std::find_if(mx.xv.begin(), mx.xv.end(), [&](const std::array<int, 3>& v) { return v[0] == mx.cs[c] && v[1] == mx.ng[c]; });
                if (it == mx.xv.end()) {
                    mx.xv.push_back({mx.cs[c], mx.ng[c], (int)xo});
                    xo += (size_t)mx.hdru[mx.cs[c]] * UNIT;
                    it = mx.xv.end() - 1;
                }
                mx.xoff.push_back((size_t)(*it)[2]);
            }
            mx.y_units = ymax;
            mx.off = wt_bytes;
            wt_bytes += (w + 4095) / 4096 * 4096;
            io_bytes = std::max(io_bytes, mx.y_units * YU * 4 * NCH);
            x_bytes = std::max(x_bytes, xo);
            m.push_back(mx);
            return (int)m.size() - 1;
        }
        mx.nsl = (K + KMAX - 1) / KMAX;
        mx.ks = K / mx.nsl;
        mx.ncb = mx.ks / 256;
        mx.hdr = (X_OFF + mx.ks * 16 + UNIT - 1) / UNIT;
        const int pairs = (mx.N + 15) / 16;
        mx.npc = (pairs + NCH - 1) / NCH;
        mx.ch_bytes = (size_t)mx.nsl * ((size_t)mx.hdr + (size_t)mx.npc * mx.ncb) * UNIT;
        mx.y_units = (size_t)mx.nsl * mx.npc * 2;
        mx.off = wt_bytes;
        wt_bytes += mx.ch_bytes * NCH;
        io_bytes = std::max(io_bytes, mx.y_units * YU * 4 * NCH);
        if (mx.nsl == 1) x_bytes = std::max(x_bytes, (size_t)mx.hdr * UNIT);
        m.push_back(mx);
        return (int)m.size() - 1;
    }
    void commit() { x_base = (io_bytes + 4095) / 4096 * 4096; }
};
void seq_gemmb(npu_sequence* seq, const geo& s, const matrix& mx) {
    const bool shared = mx.nsl == 1;
    for (int c = 0; c < NCH; c++) {
        const int col = c % 8, r = c / 8;
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)((size_t)c * mx.y_units * YU)}, {1, 1, 1, (uint32_t)(mx.y_units * YU)}, {0, 0, 0, 1});
        if (shared) {
            const size_t hb = (size_t)mx.hdr * UNIT;
            seq->npu_dma_memcpy_nd(4, 0, MM2S, IT[col], npu_bd_id(2 * r), chn(r), {0, 0, 0, (uint32_t)(s.x_base / 4)}, {1, 1, 1, (uint32_t)(hb / 4)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(2 * r + 1), chn(r), {0, 0, 0, (uint32_t)((size_t)c * mx.ch_bytes + hb)}, {1, 1, 1, (uint32_t)(mx.ch_bytes - hb)}, {0, 0, 0, 1});
        } else
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(2 * r), chn(r), {0, 0, 0, (uint32_t)((size_t)c * mx.ch_bytes)}, {1, 1, 1, (uint32_t)mx.ch_bytes}, {0, 0, 0, 1});
    }
    for (int c = 0; c < NCH; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
}
void seq_q4k(npu_sequence* seq, const geo& s, const matrix& mx) {
    for (int c = 0; c < NCH; c++) {
        const int col = c % 8, r = c / 8;
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)((size_t)c * mx.y_units * YU)}, {1, 1, 1, (uint32_t)((size_t)mx.ng[c] * 8 * YU)}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(4, 0, MM2S, IT[col], npu_bd_id(2 * r), chn(r), {0, 0, 0, (uint32_t)((s.x_base + mx.xoff[c]) / 4)}, {1, 1, 1, (uint32_t)((size_t)mx.hdru[mx.cs[c]] * UNIT / 4)}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(2 * r + 1), chn(r), {0, 0, 0, (uint32_t)mx.woff[c]}, {1, 1, 1, (uint32_t)mx.wlen[c]}, {0, 0, 0, 1});
    }
    for (int c = 0; c < NCH; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
}
void seq_attn(npu_sequence* seq, const int b0[2], const int nbk[2]) {
    const size_t yc = (size_t)A_YU * YU;
    for (int c = 0; c < NCH; c++) {
        const int col = c % 8, r = c / 8;
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)((size_t)c * yc)}, {1, 1, 1, (uint32_t)yc}, {0, 0, 0, 1});
        const int sl = c % 2, kv = 2 * (c / 4) + sl, bb = b0[sl], nb = nbk[sl];
        const size_t hb = a_hdr_unit(0, c) * UNIT, kb = a_kv_unit(0, kv, 0) * UNIT;
        seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(8 + 3 * r), chn(r), {0, 0, 0, (uint32_t)hb}, {1, 1, 1, (uint32_t)(A_HDRU * UNIT)}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(9 + 3 * r), chn(r), {0, 0, 0, (uint32_t)(kb + (size_t)16 * bb * UNIT)}, {1, 1, 1, (uint32_t)(16 * nb * UNIT)}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(10 + 3 * r), chn(r), {0, 0, 0, (uint32_t)(kb + (size_t)(64 + 32 * bb) * UNIT)}, {1, 1, 1, (uint32_t)(32 * nb * UNIT)}, {0, 0, 0, 1});
    }
    for (int c = 0; c < NCH; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
}
// dflash2_draft.cpp's to_blocks
std::vector<uint8_t> to_blocks(const float* w, size_t n) {
    std::vector<uint8_t> o(n / 8 * 9);
    for (size_t b = 0; b < n / 8; b++) {
        float mx = 0;
        for (int i = 0; i < 8; i++) mx = std::max(mx, std::fabs(w[b * 8 + i]));
        uint32_t bits;
        std::memcpy(&bits, &mx, 4);
        const int e = (int)((bits >> 23) & 0xff);
        uint8_t* d = &o[b * 9];
        if (mx == 0 || e < 6) { std::memset(d, 0, 9); continue; }
        d[0] = (uint8_t)e;
        const float inv = std::ldexp(1.0f, 133 - e);
        for (int i = 0; i < 8; i++) {
            const int q = (int)std::nearbyint(w[b * 8 + i] * inv);
            d[1 + i] = (uint8_t)(int8_t)std::max(-127, std::min(127, q));
        }
    }
    return o;
}
}  // namespace df

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "qwen35-gold CONFIG.json MAX_L OUT.bin\n";
        return 2;
    }
    LM_Config cfg;
    cfg.from_pretrained(argv[1]);
    qwen3_5vl_desc desc(cfg);
    const uint32_t max_l = std::stoul(argv[2]);
    qwen3_5vl_npu_sequence gen(desc, cfg, max_l);
    std::ofstream out_file(argv[3], std::ios::binary);
    const std::string tmp = std::string(argv[3]) + ".tmp";
    // done: the generator ends its sequence itself (cmds2seq: the layers' and the lm_head's)
    auto emit = [&](const std::string& name, auto&& make, bool done = true) {
        npu_sequence seq(device_npu2, false);
        seq.clear_cmds();
        make(&seq);
        if (!done) seq.cmds2seq();
        auto w = words(seq, tmp);
        uint32_t n = name.size(), nw = w.size();
        out_file.write(reinterpret_cast<const char*>(&n), 4).write(name.data(), n);
        out_file.write(reinterpret_cast<const char*>(&nw), 4).write(reinterpret_cast<const char*>(w.data()), nw * 4);
    };
    for (int L : {1, 2, 17, 100}) {
        emit("set_context " + std::to_string(L), [&](npu_sequence* s) { gen.gen_set_context(s, L); }, false);
        emit("attention " + std::to_string(L), [&](npu_sequence* s) { gen.gen_layer_seq(s, L, true); });
    }
    emit("linear first", [&](npu_sequence* s) { gen.gen_layer_seq(s, 1, false, true); });
    emit("linear", [&](npu_sequence* s) { gen.gen_layer_seq(s, 1, false, false); });
    emit("lm_head q4k", [&](npu_sequence* s) { gen.gen_lm_head_seq(s, desc.vocab_size_padded, desc.D, flm_q4k); });
    // the prompt's (the prefill overlay's: the acc16 matmul, conv, the Gated DeltaNet, attention)
    namespace A = qwen3_5vl_acc16;
    for (uint32_t P : {512u, 1024u, 2048u}) {
        const std::string p = " " + std::to_string(P);
        emit("mm gdn qkv" + p, [&](npu_sequence* s) { A::gen_mm(s, P, 2560, {{8192, 3 * 8192}}, 40919040, 0); });
        emit("mm gdn z" + p, [&](npu_sequence* s) { A::gen_mm(s, P, 2560, {{4096, 0}}, 53043200, 1); });
        emit("mm gdn out" + p, [&](npu_sequence* s) { A::gen_mm(s, P, 4096, {{2560, 0}}, 59105280, 0); });
        emit("mm attn qkv" + p, [&](npu_sequence* s) { A::gen_mm(s, P, 2560, {{4096, 0}, {1024, 4096 * (size_t)P}, {1024, 5120 * (size_t)P}}, 40919040, 0); });
        emit("mm attn gate" + p, [&](npu_sequence* s) { A::gen_mm(s, P, 2560, {{4096, 0}}, 50012160, 0); });
        emit("mm attn o" + p, [&](npu_sequence* s) { A::gen_mm(s, P, 4096, {{2560, 0}}, 56074240, 0); });
        emit("mm upgate" + p, [&](npu_sequence* s) { A::gen_mm(s, P, 2560, {{18432, 0}}, 0, 5); });
        emit("mm down" + p, [&](npu_sequence* s) { A::gen_mm(s, P, 9216, {{2560, 0}}, 27279360, 0, 0, true); });
        emit("conv" + p, [&](npu_sequence* s) { gen.gen_seq_conv1d(s, P + 3, 8192, P, 0); });
        for (uint32_t P0 : {0u, 7u, 600u})
            emit("mha " + std::to_string(P0) + p, [&](npu_sequence* s) { gen.gen_mha_engine_seq(s, P0, P); });
    }
    for (uint32_t T : {1u, 100u, 128u, 513u}) {
        const uint32_t P = (T + 511) / 512 * 512;
        emit("gdn " + std::to_string(T), [&](npu_sequence* s) {
            generate_gate_delta_net_prefill_sequence(*s, 8, 4, 2, 32, 128, T, (T + 127) / 128 * 128, 128, 128, 128, 0,
                                                     (3 * 8192) / 2, P * 32);
        });
    }
    // the bfp16 packer: 16 rows of 512 values (tiny, saturating and plain), packed
    {
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0, 1);
        std::vector<bf16> x(16 * 512);
        for (size_t i = 0; i < x.size(); i++) {
            float v = nd(rng) * (i % 97 == 0 ? 1e-30f : i % 89 == 0 ? 1e3f : 1.0f);
            x[i] = bf16(v);
        }
        std::vector<uint8_t> out(A::x_bytes(16, 512));
        A::pack_x(out.data(), x.data(), 16, 512, 1);
        // the case's words: the 16 x 512 bf16 inputs, then the packed bytes (padded to a word)
        std::vector<uint32_t> w(x.size() / 2 + (out.size() + 3) / 4, 0);
        std::memcpy(w.data(), x.data(), x.size() * 2);
        std::memcpy(reinterpret_cast<uint8_t*>(w.data()) + x.size() * 2, out.data(), out.size());
        const std::string name = "pack";
        uint32_t n = name.size(), nw = w.size();
        out_file.write(reinterpret_cast<const char*>(&n), 4).write(name.data(), n);
        out_file.write(reinterpret_cast<const char*>(&nw), 4).write(reinterpret_cast<const char*>(w.data()), nw * 4);
    }
    // the 8-row verify overlay's (verify_switches: the Gated DeltaNet and attention layers over 8 rows,
    // the 8-row q4_k lm_head)
    {
        const size_t LD = 8 * 2560;
        auto gl = q35v::gdn_layout::build(desc, 8);
        const int pairs[13][2] = {{0, 1}, {1, 3}, {3, 0}, {1, 0}, {0, 4}, {4, 0}, {1, 5}, {5, 1}, {0, 2}, {2, 1}, {2, 0}, {1, 6}, {6, 1}};
        for (auto& pr : pairs)
            emit("verify gdn " + std::to_string(pr[0]) + " " + std::to_string(pr[1]),
                 [&](npu_sequence* s) { q35v::gen_gdn_seq(s, gl, pr[0] * LD, pr[1] * LD); });
        auto al = q35v::attn_layout::build(desc, 8, max_l, 2);
        for (int ctx : {1, 7, 600, 16376})
            emit("verify attn " + std::to_string(ctx),
                 [&](npu_sequence* s) { q35v::gen_attn_seq(s, al, ctx, 0, LD, q35v::attn_rtp{}); });
        // lm8's stream (verify/lm8.cpp's constructor, which needs a device: copied argument for argument)
        emit("verify lm8", [&](npu_sequence* seq) {
            constexpr int D = 2560, COLS = 8, ROUNDS = (248320 + 1023) / 1024, KB = D / 256, BLK = 4736, LOOKAHEAD = 3;
            constexpr size_t COL_BYTES = (size_t)4 * KB * BLK, XT = (size_t)D / 8 * 72, XST = (size_t)KB * 72;
            constexpr size_t XBYTES = (2 * XT + 2 * XST + 63) / 64 * 64;
            const npu_tiles IT[COLS] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
            constexpr int y_arg = 0, w_arg = 1, x_arg = 2;
            const uint32_t W_PER_COL = COL_BYTES / 2, W_PER_ROUND = W_PER_COL * COLS, W_PER_STREAM = W_PER_COL / 2;
            seq->npu_dma_memcpy_nd(1, x_arg, MM2S, IT[0], npu_bd_id(0), it_channel_0, {0, 0, 0, 0}, {1, 1, 1, (uint32_t)XBYTES}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
            for (int r = 0; r < ROUNDS; r++) {
                const int bo = (r % (LOOKAHEAD + 1)) * 3;
                const npu_bd_id bd_y = npu_bd_id(1 + bo), bd_wa = npu_bd_id(2 + bo), bd_wb = npu_bd_id(3 + bo);
                for (int col = 0; col < COLS; col++) {
                    const uint32_t wo = (uint32_t)r * W_PER_ROUND + col * W_PER_COL, yo = r * 8 * 1024 + col * 1024;
                    seq->npu_dma_memcpy_nd(2, y_arg, S2MM, IT[col], bd_y, it_channel_0, {0, 0, 0, yo}, {1, 1, 1, 1024u}, {0, 0, 0, 1}, -1, 0, true, aggressive_cache);
                    seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wa, it_channel_1, {0, 0, 0, wo}, {1, 1, 1, W_PER_STREAM}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                    seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wb, it_channel_0, {0, 0, 0, wo + W_PER_STREAM}, {1, 1, 1, W_PER_STREAM}, {0, 0, 0, 1},
                                           col == 0 ? 1 : -1, 0, false, aggressive_cache);
                    if (r > LOOKAHEAD - 1) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
                }
            }
            for (int col = 0; col < COLS; col++)
                for (int i = 0; i < std::min(LOOKAHEAD, ROUNDS); i++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        }, false);
    }
    // the DFlash2 drafter's (speculate/dflash2_matmul.cpp's matrices in set_backend's order: per layer qkv, o, gate|up,
    // down, the two kernel projections (bfp16); then fc, the context's k|v, the 64k-row draft head)
    {
        df::geo g;
        int ids[8] = {};
        for (int l = 0; l < 5; l++) {
            int a = g.add(6144, 2560, true), b = g.add(2560, 4096, true), c = g.add(18432, 2560, true), d = g.add(2560, 9216, true);
            int e = g.add(640, 2560, false);
            g.add(640, 2560, false);
            if (l == 0) { ids[0] = a; ids[1] = b; ids[2] = c; ids[3] = d; ids[4] = e; }
        }
        ids[5] = g.add(2560, 12800, true);
        ids[6] = g.add(10240, 2560, true);
        ids[7] = g.add(65536, 2560, true);
        g.commit();
        const char* names[8] = {"qkv", "o", "gu", "down", "dyn", "fc", "kv", "vocab"};
        for (int i = 0; i < 8; i++)
            emit(std::string("draft ") + names[i], [&](npu_sequence* s) {
                const auto& mx = g.m[ids[i]];
                if (mx.q4k) df::seq_q4k(s, g, mx); else df::seq_gemmb(s, g, mx);
            }, false);
        const int keys[3][4] = {{0, 1, 0, 1}, {2, 2, 0, 1}, {0, 4, 0, 4}};
        for (auto& k : keys)
            emit("draft attn " + std::to_string(k[0]) + " " + std::to_string(k[1]) + " " + std::to_string(k[2]) + " " + std::to_string(k[3]),
                 [&](npu_sequence* s) { const int b0[2] = {k[0], k[2]}, nb[2] = {k[1], k[3]}; df::seq_attn(s, b0, nb); }, false);
        // the data transforms: q4k_to_npu of 4 random chunks, to_blocks of 4096 random floats (bf16 values)
        std::mt19937 rng(11);
        std::vector<uint8_t> src(4 * 4736), dst(4 * 4736);
        for (auto& b : src) b = (uint8_t)rng();
        for (int i = 0; i < 4; i++) qwen35_dflash2::q4k_to_npu(dst.data() + i * 4736, src.data() + i * 4736);
        std::normal_distribution<float> nd(0, 1);
        std::vector<float> f(4096);
        for (size_t i = 0; i < f.size(); i++) f[i] = (float)bf16(nd(rng) * (i % 61 == 0 ? 1e-38f : i % 53 == 0 ? 0.0f : 1.0f));
        auto blk = df::to_blocks(f.data(), f.size());
        std::vector<uint8_t> all;
        all.insert(all.end(), src.begin(), src.end());
        all.insert(all.end(), dst.begin(), dst.end());
        const uint8_t* fb = reinterpret_cast<const uint8_t*>(f.data());
        all.insert(all.end(), fb, fb + f.size() * 4);
        all.insert(all.end(), blk.begin(), blk.end());
        all.resize((all.size() + 3) / 4 * 4);
        const std::string name = "draft transforms";
        uint32_t n = name.size(), nw = all.size() / 4;
        out_file.write(reinterpret_cast<const char*>(&n), 4).write(name.data(), n);
        out_file.write(reinterpret_cast<const char*>(&nw), 4).write(reinterpret_cast<const char*>(all.data()), all.size());
        std::cout << "draft: x_base " << g.x_base << " wt " << g.wt_bytes << " io " << g.io_bytes << " x " << g.x_bytes << "\n";
    }
    return 0;
}
