// gemma4-attn-gold: the instruction sequences of AMD FastFlowLM's standalone Gemma 4 prefill
// attention overlays (its dev kit's FLM_Xclbin/Gemma4/attention_DH_512_prefill and
// attention_DH_256_prefill, MIT: the whole array, 2 units of 4 columns for head dim 512, 4 of 2 for
// 256), written by their generators (host/seq_gen.hpp gen_seq_1_4), for internal/llm/flmdec's Go
// port (g4attnseq.go) to be checked against word for word.
//
//   gemma4-attn-gold OUT.bin
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "npu_utils/npu_utils.hpp"
namespace a512 {
#include "attention_DH_512_prefill/host/seq_gen.hpp"
}
namespace a256 {
#include "attention_DH_256_prefill/host/seq_gen.hpp"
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
    if (argc != 2) return 2;
    std::ofstream out(argv[1], std::ios::binary);
    const std::string tmp = std::string(argv[1]) + ".tmp";
    auto put = [&](const std::string& name, const std::vector<uint32_t>& w) {
        uint32_t n = name.size(), nw = w.size();
        out.write(reinterpret_cast<const char*>(&n), 4).write(name.data(), n);
        out.write(reinterpret_cast<const char*>(&nw), 4).write(reinterpret_cast<const char*>(w.data()), nw * 4);
    };
    std::streambuf* old = std::cout.rdbuf(nullptr); // the generators print every round
    struct c { int dh; uint32_t b, e, maxl; int win; };
    const c cs[] = {{512, 0, 256, 4096, 0}, {512, 384, 1536, 4096, 0}, {256, 0, 256, 4096, 512}, {256, 640, 2048, 8192, 512}};
    for (const c& k : cs) {
        npu_sequence seq(device_npu2, false);
        seq.clear_cmds();
        const size_t kv = (size_t)2 * k.maxl * k.dh * 2;
        if (k.dh == 512) a512::gen_seq_1_4(&seq, k.b, k.e, k.maxl, k.win, 8, 512, 8, 4, 2, kv, false);
        else a256::gen_seq_1_4(&seq, k.b, k.e, k.maxl, k.win, 16, 256, 8, 4, 2, kv, true);
        put("attn " + std::to_string(k.dh) + " " + std::to_string(k.b) + " " + std::to_string(k.e) + " " + std::to_string(k.maxl), words(seq, tmp));
    }
    std::cout.rdbuf(old);
    return 0;
}
