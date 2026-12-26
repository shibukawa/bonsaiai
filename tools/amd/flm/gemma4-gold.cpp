// gemma4-gold: the instruction sequences AMD FastFlowLM's Gemma 4 decode layer
// (its dev kit's FLM_Xclbin/Gemma4/decoding, MIT) and its LM head (Gemma4/lm_head_npu_bin) are
// run with, written by FastFlowLM's own host code (decoding/host/decoding_layer.cpp's
// _gen_sequence, lm_head_npu_bin/host/host.cpp's generate_seq), for internal/llm/flmdec's Go
// port (g4seq.go) to be checked against word for word.
//
//   gemma4-gold CONFIG.json MAX_L OUT.bin
//
// CONFIG.json is a Gemma 4 E2B or E4B release's config.json (its text_config read). OUT.bin is the
// cases in turn, each [u32 name length][name][u32 words][words]. Built against the dev kit's
// sources (tools/amd/flm/build.sh gemma4-gold): decoding_layer.cpp is compiled as it is, and a
// layer object is filled with the fields its constructor derives (that constructor needs a
// device), copied from it.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <new>
#include <string>
#include <vector>

#include "decoding_layer.hpp"

#define main lm_head_host_main
#include "lm_head_host.cpp"
#undef main

static std::vector<uint32_t> words(npu_sequence& seq, const std::string& tmp) {
    seq.write_out_sequence(tmp);
    std::ifstream f(tmp, std::ios::binary | std::ios::ate);
    std::vector<uint32_t> w((size_t)f.tellg() / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(w.data()), w.size() * 4);
    std::remove(tmp.c_str());
    return w;
}

// fill is decoding_layer's constructor without its device buffers (decoding_layer.cpp lines
// 5-124 of the dev kit at c8106a2).
static void fill(decoding_layer* d, const nlohmann::json& c, int layer_idx, int max_l) {
    // the members decoding_layer.hpp initializes in the class (no constructor runs here)
    d->x_arg_id = 0; d->proj_arg_id = 1; d->rms_arg_id = 2; d->rope_rms_arg_id = 3; d->kv_cache_arg_id = 4;
    d->MAX_L = max_l;
    d->num_hidden_layers = c["num_hidden_layers"];
    d->layer_idx = layer_idx;
    d->num_kv_per_round = c["num_key_value_heads"];
    d->num_kv_shared_layers = c["num_kv_shared_layers"];
    const int D = c["hidden_size"];
    d->full_attn_period = D == 1536 ? 5 : 6;
    d->is_swa_layer = d->is_sliding_window_layer(layer_idx);
    d->shall_skip_kv = d->skip_kv(layer_idx);
    d->DH = d->is_swa_layer ? (int)c["head_dim"] : (int)c["global_head_dim"];
    d->DQ = d->DH * (int)c["num_attention_heads"];
    d->DK = d->DH * (int)c["num_key_value_heads"];
    d->DV = d->DK;
    d->hidden_size_per_layer_input = c["hidden_size_per_layer_input"];
    d->num_kv_heads = c["num_key_value_heads"];
    d->intermediate_size = c["intermediate_size"];
    d->use_double_wide_mlp = c["use_double_wide_mlp"];
    if (d->shall_skip_kv && d->use_double_wide_mlp) d->intermediate_size *= 2;
    d->D = D;
    d->kv_cache_size = (size_t)max_l * (d->DK + d->DV);
    d->w_qkv_offset = 0;
    d->w_o_offset = d->w_qkv_offset + (d->shall_skip_kv ? d->DQ : (d->DQ + d->DK + d->DV)) * D * 5 / 8 / sizeof(bf16);
    d->w_up_offset = d->w_o_offset + D * d->DQ * 5 / 8 / sizeof(bf16);
    d->w_down_offset = d->w_up_offset + (2 * d->intermediate_size) * D * 5 / 8 / sizeof(bf16);
    d->w_per_layer_input_proj_offset = d->w_down_offset + d->intermediate_size * D * 5 / 8 / sizeof(bf16);
    d->w_inp_gate_offset = d->w_per_layer_input_proj_offset + (size_t)d->hidden_size_per_layer_input * D;
    d->w_inp_up_offset = d->w_inp_gate_offset + (size_t)d->hidden_size_per_layer_input * D;
    d->has_qk_norm = true;
    d->tb_size = 0;
    d->L_CHUNK = 16;
    if (D == 1536) {
        d->l_qk_address = 57344; d->l_kv_address = 14976; d->swa_l_qk_address = 9216; d->swa_l_kv_address = 40960;
        d->proj_swa_address = 33280; d->proj_skip_address = 49664; d->rms_swa_address = 52224; d->rms_skip_address = 25600;
        d->rope_skip_kv_address = 33792; d->swa_rope_skip_kv_address = 33280; d->glu_skip_address = 34816;
    } else {
        d->l_qk_address = 57344; d->l_kv_address = 14976; d->swa_l_qk_address = 53248; d->swa_l_kv_address = 57664;
        d->proj_swa_address = 33280; d->proj_skip_address = 49664; d->rms_swa_address = 55328; d->rms_skip_address = 55392;
        d->rope_skip_kv_address = 34816; d->swa_rope_skip_kv_address = 33792; d->glu_skip_address = 30720;
    }
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "gemma4-gold CONFIG.json MAX_L OUT.bin\n";
        return 2;
    }
    std::ifstream cf(argv[1]);
    nlohmann::json j = nlohmann::json::parse(cf);
    const nlohmann::json c = j.contains("text_config") ? j["text_config"] : j;
    const int max_l = std::stoi(argv[2]);
    std::ofstream out_file(argv[3], std::ios::binary);
    const std::string tmp = std::string(argv[3]) + ".tmp";
    auto emit = [&](const std::string& name, auto&& make) {
        npu_sequence seq(device_npu2, false);
        seq.clear_cmds();
        make(&seq);
        auto w = words(seq, tmp);
        uint32_t n = name.size(), nw = w.size();
        out_file.write(reinterpret_cast<const char*>(&n), 4).write(name.data(), n);
        out_file.write(reinterpret_cast<const char*>(&nw), 4).write(reinterpret_cast<const char*>(w.data()), nw * 4);
    };
    const int layers = c["num_hidden_layers"];
    const int shared = c["num_kv_shared_layers"];
    const int period = (int)c["hidden_size"] == 1536 ? 5 : 6;
    // a layer of each kind: sliding and full, with keys and values of its own and shared
    const int first_shared = layers - shared;
    int kinds[4] = {0, period - 1, first_shared, 0};
    for (int i = first_shared; i < layers; i++)
        if (i % period == period - 1) { kinds[3] = i; break; }
    if (kinds[2] % period == period - 1) kinds[2]++;
    alignas(decoding_layer) static unsigned char mem[sizeof(decoding_layer)];
    auto* d = reinterpret_cast<decoding_layer*>(mem);
    for (int li : kinds) {
        fill(d, c, li, max_l);
        for (int L : {1, 2, 17, 100, 512, 600}) {
            emit("layer " + std::to_string(li) + " L " + std::to_string(L), [&](npu_sequence* s) { d->_gen_sequence(s, L); });
        }
    }
    const int D = c["hidden_size"];
    const int vocab = c["vocab_size"];
    const int vpad = (vocab + 1023) / 1024 * 1024;
    emit("lm_head", [&](npu_sequence* s) { generate_seq(s, vpad, D, (float)c["final_logit_softcapping"]); });
    return 0;
}
