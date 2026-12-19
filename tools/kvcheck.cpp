// 校验增量推理与整段前向的最后一个位置是否一致
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "model.h"

using namespace zy;

int main() {
    Model m;
    uint64_t vh = 0;
    std::string err;
    if (!m.load("models/base.bin", &vh, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }
    std::vector<int> ids;
    for (int i = 0; i < 40; ++i) ids.push_back(100 + (i * 37) % 3000);

    std::vector<float> full;
    m.forward(ids.data(), (int)ids.size(), full);

    m.kv_reset();
    std::vector<float> last;
    for (size_t i = 0; i < ids.size(); ++i) m.kv_forward(ids[i], (int)i, last);

    const int V = m.cfg.vocab_size;
    const float* ref = &full[(size_t)(ids.size() - 1) * V];
    double maxd = 0;
    int arg_full = 0, arg_kv = 0;
    for (int v = 0; v < V; ++v) {
        maxd = std::max(maxd, (double)std::fabs(last[v] - ref[v]));
        if (ref[v] > ref[arg_full]) arg_full = v;
        if (last[v] > last[arg_kv]) arg_kv = v;
    }
    std::printf("maxdiff %.3g  argmax full=%d kv=%d\n", maxd, arg_full, arg_kv);
    return maxd < 1e-3 && arg_full == arg_kv ? 0 : 2;
}