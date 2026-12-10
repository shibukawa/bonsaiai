// prefill-gold: the instruction sequences AMD FastFlowLM's own host code (its dev kit's
// FLM_Xclbin/Qwen4/prefill_overlay/host/overlay_host.hpp, MIT) writes for the prefill overlay, for
// internal/llm/flmdec's Go port to be checked against word for word.
//
//   prefill-gold switch OUT.bin        gen_switch alone (the op switch's commands, with the header)
//   prefill-gold cases CASES.txt OUT.bin   each case's gen_dq_seq: [u32 words][words] in turn
//
// A case is a line: NAME FROM FMT ACT DIN JOBS, then JOBS lines
//   ROW ROWS GROUPS Y_OFF Y_PITCH BASE GUNITS U S NC NB G W_CH REPS
// (overlay::dq_job and its dq_weights; FROM -1 switches first). Built by tools/amd/flm/build.sh.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "overlay_host.hpp"

static std::vector<uint32_t> words(npu_sequence& seq, const std::string& tmp) {
    seq.write_out_sequence(tmp);
    std::ifstream f(tmp, std::ios::binary | std::ios::ate);
    std::vector<uint32_t> w((size_t)f.tellg() / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(w.data()), w.size() * 4);
    return w;
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const std::string mode = argv[1], tmp = std::string(argv[argc - 1]) + ".tmp";
    npu_sequence seq(device_npu2, false);
    if (mode == "switch") {
        seq.clear_cmds();
        overlay::gen_switch(&seq);
        seq.cmds2seq();
        auto w = words(seq, tmp);
        std::ofstream(argv[2], std::ios::binary).write(reinterpret_cast<const char*>(w.data()), w.size() * 4);
        std::remove(tmp.c_str());
        return 0;
    }
    std::ifstream in(argv[2]);
    std::ofstream out(argv[3], std::ios::binary);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream h(line);
        std::string name;
        int from, fmt, act, n;
        uint32_t din;
        h >> name >> from >> fmt >> act >> din >> n;
        std::vector<overlay::dq_job> jobs(n);
        for (auto& j : jobs) {
            std::getline(in, line);
            std::istringstream s(line);
            size_t y_off, base, w_ch;
            s >> j.row >> j.rows >> j.groups >> y_off >> j.y_pitch >> base >> j.w.gunits >> j.w.U >> j.w.S >> j.w.nc >>
                j.w.nb >> j.w.G >> w_ch >> j.w.reps;
            j.y_off = y_off;
            j.w.base = base;
            j.w.w_ch = w_ch;
            j.w.fmt = fmt;
        }
        int configured = from;
        overlay::gen_dq_seq(&seq, configured, jobs, din, fmt, act);
        auto w = words(seq, tmp);
        const uint32_t nw = (uint32_t)w.size();
        out.write(reinterpret_cast<const char*>(&nw), 4);
        out.write(reinterpret_cast<const char*>(w.data()), w.size() * 4);
        std::cerr << name << ": " << nw << " words" << std::endl;
    }
    std::remove(tmp.c_str());
    return 0;
}
