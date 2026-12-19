#include "chat.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "selfcheck.h"

namespace zy {
namespace {

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

bool ChatEngine::init(const ChatOptions& opt, std::string* err) {
    opt_ = opt;
    if (!Vocab::load(opt_.vocab_path, vocab_, err)) return false;
    if (!model_.load(opt_.model_path, &vocab_hash_, err)) return false;
    if (vocab_hash_ != 0 && vocab_hash_ != vocab_.hash) {
        if (err)
            *err = fmt("词表与模型不匹配（模型记录 %llx，当前词表 %llx）。词表在训练后必须冻结。",
                       (unsigned long long)vocab_hash_, (unsigned long long)vocab_.hash);
        return false;
    }
    if (model_.cfg.vocab_size != vocab_.size()) {
        if (err)
            *err = fmt("词表大小 %d 与模型输出维度 %d 不一致", vocab_.size(), model_.cfg.vocab_size);
        return false;
    }
    tok_ = std::make_unique<Tokenizer>(vocab_);
    rng_ = Rng(opt_.seed ? opt_.seed : (uint64_t)(now_seconds() * 1e6));
    if (opt_.retrieval.endpoint.empty()) {
        const char* ep = std::getenv("ZHIYU_SEARCH_ENDPOINT");
        if (ep && *ep) opt_.retrieval.endpoint = ep;
    }
    if (opt_.retrieval.api_key.empty()) {
        const char* key = std::getenv("ZHIYU_SEARCH_KEY");
        if (key && *key) opt_.retrieval.api_key = key;
    }
    history_.clear();
    return true;
}

std::string ChatEngine::build_prompt(const std::string& question, const std::string& context) const {
    std::string p;
    p += "系统：你是 hnal-1，一个运行在本地的小型中文助手，回答简洁，只依据学到的知识和本轮资料。\n";
    if (!context.empty()) p += context + "\n";
    for (const auto& t : history_) {
        p += "用户：" + t.user + "\n";
        p += "助手：" + t.assistant + "\n";
    }
    p += "用户：" + question + "\n";
    p += "助手：";
    return p;
}

std::string ChatEngine::answer(const std::string& question, std::vector<std::string>* trace) {
    std::vector<std::string> local_trace;
    std::vector<std::string>& tr = trace ? *trace : local_trace;
    const double t_start = now_seconds();

    std::string context;
    if (opt_.web && opt_.retrieval.enabled) {
        auto docs = retrieve(question, opt_.retrieval, &tr);
        context = build_context_block(docs, opt_.retrieval.max_context_chars);
        tr.push_back(fmt("拼入资料 %zu 条，%zu 字符", docs.size(), context.size()));
    }

    std::string prompt = build_prompt(question, context);
    std::vector<int> ids = tok_->encode(prompt);
    const int max_seq = model_.cfg.max_seq;
    int reserve = std::min(opt_.max_new, std::max(16, max_seq / 2));
    int budget = std::max(16, max_seq - reserve);
    if ((int)ids.size() > budget) ids.erase(ids.begin(), ids.end() - budget);

    std::vector<int> gen;
    std::vector<float> logits;
    std::string printed;
    const int V = model_.cfg.vocab_size;

    // 预填 prompt，建立增量 K/V 缓存；之后每生成一个词只算一个位置
    model_.kv_reset();
    for (size_t i = 0; i < ids.size(); ++i) model_.kv_forward(ids[i], (int)i, logits);

    for (int step = 0; step < opt_.max_new; ++step) {
        if (logits.size() != (size_t)V) break;
        int next = sample_next_token(logits, ids, opt_.sample, rng_);
        if (next == TOK_EOS || next == TOK_PAD) break;
        ids.push_back(next);
        gen.push_back(next);

        std::string text = tok_->decode(gen);
        if (opt_.stream && text.size() > printed.size()) {
            std::fwrite(text.data() + printed.size(), 1, text.size() - printed.size(), stdout);
            std::fflush(stdout);
            printed = text;
        }

        if (ends_with(text, "用户：") || text.find("\n用户：") != std::string::npos) break;
        // 模型没学过 EOS，给一个句末/换行/循环的停止条件，避免每次都硬跑满 max_new
        if (text.size() >= 30 && (ends_with(text, "。") || ends_with(text, "！") ||
                                  ends_with(text, "？") || ends_with(text, "”")))
            break;
        if (text.size() >= 24 && text.back() == '\n') break;
        if (text.size() > 60) {
            std::string tail = text.substr(text.size() - 12);
            if (text.find(tail) != text.size() - 12) break;
        }

        if (ids.size() >= (size_t)max_seq) break;
        model_.kv_forward(next, (int)ids.size() - 1, logits);
    }
    if (opt_.stream && !printed.empty()) std::fputc('\n', stdout);

    std::string raw = tok_->decode(gen);
    size_t cut = raw.find("用户：");
    if (cut != std::string::npos) raw = raw.substr(0, cut);
    raw = trim(raw);

    SelfCheckResult checked = self_check(question, raw, 1200);
    for (const auto& n : checked.notes) tr.push_back("自检: " + n);
    const double elapsed = now_seconds() - t_start;
    tr.push_back(fmt("生成 %zu token，用时 %.2fs（%.1f tok/s）", gen.size(), elapsed,
                     gen.size() / std::max(1e-6, elapsed)));

    if (opt_.debug) {
        for (const auto& line : tr) ZY_INFO("%s", line.c_str());
        ZY_INFO("相关度 %.2f", checked.relevance);
    }

    history_.push_back({question, checked.text});
    if (history_.size() > 4) history_.erase(history_.begin());
    return checked.text;
}

}  // namespace zy