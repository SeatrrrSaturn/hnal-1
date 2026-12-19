// zhiyu - 对话引擎：拼上下文、前向、采样、自检
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "model.h"
#include "retrieval.h"
#include "sampler.h"
#include "vocab.h"

namespace zy {

struct ChatOptions {
    std::string model_path = "models/base.bin";
    std::string vocab_path = "vocab/vocab.txt";
    SampleConfig sample;
    int max_new = 120;
    bool stream = true;
    bool web = false;
    bool debug = false;
    uint64_t seed = 0;  // 0 表示每次启动随机
    int threads = 4;    // 推理线程数；这个规模 4 线程比 8 线程快
    RetrievalConfig retrieval;
};

struct Turn {
    std::string user;
    std::string assistant;
};

class ChatEngine {
public:
    bool init(const ChatOptions& opt, std::string* err);
    std::string answer(const std::string& question, std::vector<std::string>* trace = nullptr);
    void reset() { history_.clear(); }
    const Model& model() const { return model_; }
    const Vocab& vocab() const { return vocab_; }
    const ChatOptions& options() const { return opt_; }
    ChatOptions& options_mut() { return opt_; }
    size_t history_size() const { return history_.size(); }

private:
    std::string build_prompt(const std::string& question, const std::string& context) const;

    ChatOptions opt_;
    Model model_;
    Vocab vocab_;
    std::unique_ptr<Tokenizer> tok_;
    std::vector<Turn> history_;
    Rng rng_;
    uint64_t vocab_hash_ = 0;
};

}  // namespace zy