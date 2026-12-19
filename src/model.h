// zhiyu - 手写小型 Transformer（前向 / 反向 / AdamW / 存盘）
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "util.h"

namespace zy {

struct ModelConfig {
    int vocab_size = 0;
    int d_model = 128;
    int n_layers = 4;
    int n_heads = 4;
    int d_ff = 512;
    int max_seq = 128;
    float ln_eps = 1e-5f;

    int head_dim() const { return d_model / n_heads; }
    bool valid() const {
        return vocab_size > 0 && d_model > 0 && n_heads > 0 && d_model % n_heads == 0 &&
               n_layers > 0 && d_ff > 0 && max_seq > 0;
    }
    std::string describe() const {
        return fmt("vocab=%d d_model=%d layers=%d heads=%d d_ff=%d ctx=%d", vocab_size, d_model,
                   n_layers, n_heads, d_ff, max_seq);
    }
};

struct Param {
    std::string name;
    int rows = 0, cols = 1;
    std::vector<float> w, g, m, v;

    size_t size() const { return (size_t)rows * cols; }
    void alloc() {
        w.assign(size(), 0.f);
        g.assign(size(), 0.f);
        m.assign(size(), 0.f);
        v.assign(size(), 0.f);
    }
};

struct LayerRef {
    int ln1g, ln1b, wqkv, wo, ln2g, ln2b, w1, b1, w2, b2;
};

class Model {
public:
    ModelConfig cfg;
    std::vector<Param> params;
    std::vector<LayerRef> layer_refs;
    int tok_emb = -1, pos_emb = -1, lnf_g = -1, lnf_b = -1;
    long long step = 0;

    void init(const ModelConfig& c, Rng& rng);

    // 前向：tokens 长度 T，输出 logits [T * vocab]
    void forward(const int* tokens, int T, std::vector<float>& logits);

    // 增量推理：每次喂一个 token，内部缓存 K/V，只算最后一个位置的 logits
    void kv_reset();
    void kv_forward(int token, int pos, std::vector<float>& logits);

    // 前向 + 反向（梯度累加，不清零、不更新）
    float backward_accumulate(const int* tokens, int T);

    // 只算 loss，不反传（用于梯度检查 / 验证集）
    float loss_only(const int* tokens, int T);

    void zero_grad();
    void scale_grads(float s);
    void adam_step(float lr, float weight_decay, float grad_clip);

    bool save(const std::string& path, uint64_t vocab_hash, std::string* err = nullptr) const;
    bool load(const std::string& path, uint64_t* vocab_hash, std::string* err = nullptr);

    size_t num_params() const;
    void summary() const;

private:
    struct LayerCache {
        std::vector<float> xin, ln1, mean1, rstd1;
        std::vector<float> qkv;
        std::vector<float> attn;  // [H*T*T]
        std::vector<float> concat;
        std::vector<float> proj, x1;
        std::vector<float> ln2, mean2, rstd2;
        std::vector<float> ff1, gelu, ff2;
    };
    std::vector<LayerCache> cache_;
    int cache_T_ = 0;
    std::vector<float> xf_, meanf_, rstdf_, logits_, xfin_;

    // 增量推理缓存
    std::vector<std::vector<float>> kv_k_, kv_v_;  // [layer][max_seq * D]
    std::vector<float> kx_, kln_, kqkv_, katt_, kproj_, kx1_, kln2_, kff1_, kgelu_, kff2_, kxf_, kscore_;
    int kv_pos_ = -1;
};

}  // namespace zy