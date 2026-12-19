#include "trainer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

#include "sampler.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace zy {
namespace {

float lr_at(int step, int total, int warmup, float base_lr) {
    if (step < warmup && warmup > 0) return base_lr * (float)(step + 1) / (float)warmup;
    double prog = (double)(step - warmup) / (double)std::max(1, total - warmup);
    prog = std::min(1.0, std::max(0.0, prog));
    double factor = 0.1 + 0.9 * 0.5 * (1.0 + std::cos(3.141592653589793 * prog));
    return (float)(base_lr * factor);
}

std::string sample_text(Model& model, const Tokenizer& tok, const std::string& prompt, int n,
                        float temp, Rng& rng) {
    std::vector<int> ids = tok.encode(prompt);
    if (ids.empty()) ids.push_back(TOK_BOS);
    const size_t prompt_len = ids.size();
    std::vector<float> logits;
    std::vector<float> cand(model.cfg.vocab_size);
    SampleConfig sc;
    sc.temperature = temp;
    sc.top_k = 40;
    sc.top_p = 0.9f;
    for (int i = 0; i < n; ++i) {
        int T = (int)std::min<size_t>(ids.size(), (size_t)model.cfg.max_seq);
        model.forward(ids.data() + (ids.size() - T), T, logits);
        std::copy(&logits[(size_t)(T - 1) * model.cfg.vocab_size],
                  &logits[(size_t)(T - 1) * model.cfg.vocab_size] + model.cfg.vocab_size,
                  cand.begin());
        int next = sample_next_token(cand, ids, sc, rng);
        if (next == TOK_EOS) break;
        ids.push_back(next);
    }
    std::vector<int> gen(ids.begin() + prompt_len, ids.end());
    return tok.decode(gen);
}

}  // namespace

bool run_training(const TrainOptions& opt, TrainReport* report, std::string* err) {
#ifdef _OPENMP
    if (opt.threads > 0) omp_set_num_threads(opt.threads);
#endif
    Vocab vocab;
    if (!Vocab::load(opt.vocab_path, vocab, err)) return false;
    Tokenizer tok(vocab);

    std::vector<int> data;
    for (const auto& path : opt.data_files) {
        std::string raw = read_file(path);
        if (raw.empty()) {
            ZY_WARN("语料为空: %s", path.c_str());
            continue;
        }
        // 只解码预算内的前缀，避免小规模试跑也要扫全文件
        size_t budget = (size_t)std::max(0, opt.max_tokens - (int)data.size());
        size_t max_bytes = budget * 24 + 65536;
        if (raw.size() > max_bytes) {
            raw.resize(max_bytes);
            while (!raw.empty() && ((unsigned char)raw.back() & 0xC0) == 0x80) raw.pop_back();
        }
        raw.erase(std::remove(raw.begin(), raw.end(), '\r'), raw.end());

        // 按空行切段，每段末尾补 EOS：让模型学到“一段话/一个回答结束”这件事，
        // 而不是整个大文件只在最后有一个 EOS。
        size_t total_ids = 0;
        auto feed = [&](size_t begin, size_t end) {
            if (begin >= end || (int)data.size() >= opt.max_tokens) return;
            std::string seg = raw.substr(begin, end - begin);
            auto ids = tok.encode(seg);
            if (ids.empty()) return;
            data.insert(data.end(), ids.begin(), ids.end());
            data.push_back(TOK_EOS);
            total_ids += ids.size() + 1;
        };
        size_t start = 0;
        for (size_t i = 0; i + 1 < raw.size(); ++i) {
            if (raw[i] == '\n' && raw[i + 1] == '\n') {
                feed(start, i);
                start = i + 2;
                while (start < raw.size() && raw[start] == '\n') ++start;
                i = start > 0 ? start - 1 : 0;
                if ((int)data.size() >= opt.max_tokens) break;
            }
        }
        if ((int)data.size() < opt.max_tokens) feed(start, raw.size());
        ZY_INFO("载入语料 %s: %zu 字符 -> %zu token（分段 EOS）", path.c_str(), raw.size(), total_ids);
        if ((int)data.size() >= opt.max_tokens) break;
    }
    if ((int)data.size() > opt.max_tokens) data.resize(opt.max_tokens);
    if (data.size() < (size_t)(opt.seq + 2) * 4) {
        if (err) *err = "训练语料太少";
        return false;
    }

    size_t val_size = std::max<size_t>((size_t)(opt.seq + 2) * 8, data.size() / 50);
    size_t n_train = data.size() - val_size;
    ZY_INFO("训练 token: %zu，验证 token: %zu", n_train, val_size);

    Model model;
    Rng rng(20261214ull);
    if (!opt.resume.empty()) {
        uint64_t vh = 0;
        if (!model.load(opt.resume, &vh, err)) return false;
        ZY_INFO("续训: %s (step %lld)", opt.resume.c_str(), (long long)model.step);
        if (model.cfg.vocab_size != vocab.size()) {
            if (err) *err = "续训模型与词表不匹配";
            return false;
        }
    } else {
        ModelConfig cfg = opt.cfg;
        cfg.vocab_size = vocab.size();
        cfg.max_seq = opt.seq;
        if (!cfg.valid()) {
            if (err) *err = "模型配置非法";
            return false;
        }
        model.init(cfg, rng);
    }
    model.summary();

    std::string head =
        "step,train_loss,val_loss,lr,tokens_per_sec,elapsed_s\n";
    if (!file_exists(opt.log_csv)) write_file(opt.log_csv, head);

    const int B = opt.batch, T = opt.seq;
    std::vector<int> sequence(T + 1);
    Rng data_rng(97531ull);
    float running = 0.f;
    int running_n = 0;
    double t0 = now_seconds();
    double tokens_done = 0;
    float last_val = -1.f;
    int start_step = (int)model.step;

    for (int step = 0; step < opt.steps; ++step) {
        model.zero_grad();
        float batch_loss = 0.f;
        for (int b = 0; b < B; ++b) {
            size_t off = (size_t)data_rng.uniform_int(0, (int)(n_train - (T + 1)));
            std::copy(data.begin() + off, data.begin() + off + T + 1, sequence.begin());
            batch_loss += model.backward_accumulate(sequence.data(), T);
        }
        batch_loss /= (float)B;
        model.scale_grads(1.f / (float)B);
        float lr = lr_at(step, opt.steps, opt.warmup, opt.lr);
        model.adam_step(lr, opt.weight_decay, opt.grad_clip);
        tokens_done += (double)B * T;
        running += batch_loss;
        running_n++;

        if ((step + 1) % opt.log_every == 0 || step == 0) {
            double elapsed = now_seconds() - t0;
            double tps = tokens_done / std::max(1e-6, elapsed);
            double eta = (opt.steps - step - 1) * (elapsed / (step + 1));
            ZY_INFO("step %d/%d  loss %.4f  lr %.2e  %.0f tok/s  已用 %.1f min  剩余 %.1f min",
                    start_step + step + 1, start_step + opt.steps, running / running_n, lr, tps,
                    elapsed / 60.0, eta / 60.0);
            write_file(opt.log_csv,
                       fmt("%d,%.5f,%.5f,%.6g,%.0f,%.1f\n", start_step + step + 1, running / running_n,
                           last_val, lr, tps, elapsed),
                       true);
            running = 0.f;
            running_n = 0;
        }

        bool last = (step + 1 == opt.steps);
        if ((step + 1) % opt.save_every == 0 || last) {
            // 验证
            double vloss = 0.0;
            int vn = 8;
            for (int k = 0; k < vn; ++k) {
                size_t off = n_train + (size_t)k * (T + 1);
                if (off + T + 1 > data.size()) off = n_train;
                vloss += model.loss_only(data.data() + off, T);
            }
            last_val = (float)(vloss / vn);
            ZY_INFO("验证 loss %.4f", last_val);
            if (!model.save(opt.out, vocab.hash, err)) return false;
            ZY_INFO("已冻结存盘: %s", opt.out.c_str());
            std::string sample = sample_text(model, tok, "中国", 40, 0.8f, rng);
            ZY_INFO("样例: %s", sample.c_str());
        }
    }

    if (report) {
        report->steps = opt.steps;
        report->train_loss = running_n ? running / running_n : 0.f;
        report->val_loss = last_val;
        report->seconds = now_seconds() - t0;
    }
    return true;
}

int run_gradcheck() {
    ZY_INFO("开始数值梯度检查（小模型）");
    ModelConfig cfg;
    cfg.vocab_size = 64;
    cfg.d_model = 16;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.d_ff = 32;
    cfg.max_seq = 8;
    Model model;
    Rng rng(1234);
    model.init(cfg, rng);

    const int T = 8;
    std::vector<int> tokens(T);
    for (int i = 0; i < T; ++i) tokens[i] = rng.uniform_int(0, cfg.vocab_size);

    model.zero_grad();
    float loss = model.backward_accumulate(tokens.data(), T);
    ZY_INFO("loss = %.6f", loss);

    Rng pick(99);
    int bad = 0, checked = 0;
    for (int attempt = 0; attempt < 60 && checked < 8; ++attempt) {
        int pi = pick.uniform_int(0, (int)model.params.size());
        auto& p = model.params[pi];
        if (p.w.empty()) continue;
        int idx = pick.uniform_int(0, (int)p.w.size());
        float analytic = p.g[idx];
        if (std::fabs(analytic) < 1e-3f) continue;  // 数值差分分辨率不够，跳过极小梯度
        float orig = p.w[idx];
        float eps = 1e-2f;
        p.w[idx] = orig + eps;
        float lp = model.loss_only(tokens.data(), T);
        p.w[idx] = orig - eps;
        float lm = model.loss_only(tokens.data(), T);
        p.w[idx] = orig;
        float numeric = (lp - lm) / (2 * eps);
        float denom = std::max(1e-4f, std::max(std::fabs(analytic), std::fabs(numeric)));
        float rel = std::fabs(analytic - numeric) / denom;
        bool ok = rel < 0.1f;
        if (!ok) ++bad;
        ++checked;
        ZY_INFO("%-14s[%d] 解析 %.6f 数值 %.6f 相对误差 %.4f %s", p.name.c_str(), idx,
                analytic, numeric, rel, ok ? "OK" : "FAIL");
    }
    if (checked == 0) ZY_WARN("没有找到足够大的梯度样本");
    ZY_INFO(bad == 0 ? "梯度检查通过" : "梯度检查存在偏差");
    return bad == 0 ? 0 : 1;
}

}  // namespace zy