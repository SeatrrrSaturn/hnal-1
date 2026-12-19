// zhiyu - 采样策略：贪心 / 温度 / top-k / top-p / 重复惩罚
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "util.h"

namespace zy {

struct SampleConfig {
    bool greedy = false;
    float temperature = 0.8f;
    int top_k = 40;
    float top_p = 0.9f;
    float repetition_penalty = 1.15f;
    int repetition_window = 64;
};

// 就地修改 logits 并返回选中的 token id
inline int sample_next_token(std::vector<float>& logits, const std::vector<int>& recent,
                             const SampleConfig& cfg, Rng& rng) {
    const int V = (int)logits.size();
    if (V <= 0) return 0;

    // 重复惩罚：最近出现过的词降权（正 logit 除、负 logit 乘）
    if (cfg.repetition_penalty > 1.0f && !recent.empty()) {
        int start = std::max(0, (int)recent.size() - cfg.repetition_window);
        for (int i = start; i < (int)recent.size(); ++i) {
            int id = recent[i];
            if (id < 0 || id >= V) continue;
            float& v = logits[id];
            v = v > 0 ? v / cfg.repetition_penalty : v * cfg.repetition_penalty;
        }
    }

    if (cfg.greedy || cfg.temperature <= 0.01f) {
        int best = 0;
        for (int i = 1; i < V; ++i)
            if (logits[i] > logits[best]) best = i;
        return best;
    }

    const float invT = 1.0f / cfg.temperature;
    for (float& v : logits) v *= invT;

    // top-k
    int k = cfg.top_k > 0 ? std::min(cfg.top_k, V) : V;
    std::vector<int> idx(V);
    for (int i = 0; i < V; ++i) idx[i] = i;
    if (k < V) {
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return logits[a] > logits[b]; });
        idx.resize(k);
    } else {
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    }

    // softmax（数值稳定）
    float maxv = logits[idx[0]];
    double sum = 0.0;
    std::vector<float> probs(idx.size());
    for (size_t i = 0; i < idx.size(); ++i) {
        probs[i] = std::exp(logits[idx[i]] - maxv);
        sum += probs[i];
    }
    for (float& p : probs) p = (float)(p / sum);

    // top-p 截断
    size_t keep = probs.size();
    if (cfg.top_p > 0.f && cfg.top_p < 1.f) {
        double acc = 0.0;
        keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            acc += probs[i];
            keep = i + 1;
            if (acc >= cfg.top_p) break;
        }
        keep = std::max<size_t>(1, keep);
        double s2 = 0.0;
        for (size_t i = 0; i < keep; ++i) s2 += probs[i];
        for (size_t i = 0; i < keep; ++i) probs[i] = (float)(probs[i] / s2);
    }

    double r = rng.uniform();
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return idx[i];
    }
    return idx[keep - 1];
}

}  // namespace zy