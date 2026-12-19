// zhiyu - 固定词表：出厂时确定，训练与推理共用
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "util.h"

namespace zy {

// 固定 ID 分配（与词表文件无关，任何模型实例都一样）
enum SpecialId : int {
    TOK_PAD = 0,
    TOK_UNK = 1,
    TOK_BOS = 2,
    TOK_EOS = 3,
    TOK_SYSTEM = 4,
    TOK_USER = 5,
    TOK_ASSISTANT = 6,
    TOK_CTX = 7,      // 检索材料开始
    TOK_ENDCTX = 8,   // 检索材料结束
    TOK_SPACE = 9,    // 空格
    TOK_BYTE_BASE = 10,  // 10 .. 265 对应 256 个字节，兜底编码罕见字符
    TOK_REG_BASE = 266,  // 常规词表起点
};

struct Vocab {
    std::vector<std::string> tokens;                       // id -> 文本
    std::unordered_map<std::string, int> index;            // 文本 -> id
    int max_token_cps = 1;
    uint64_t hash = 0;

    void init_base();
    int add_token(const std::string& text);  // 已存在则返回旧 id
    int size() const { return (int)tokens.size(); }
    const std::string& token(int id) const;
    int find(const std::string& text) const;
    int regular_count() const { return size() - TOK_REG_BASE; }

    static bool load(const std::string& path, Vocab& out, std::string* err = nullptr);
    bool save(const std::string& path) const;
    void recompute_max_len();
};

// ---------- 文本规范化 + 分词 ----------
std::string normalize_text(const std::string& raw);

class Tokenizer {
public:
    explicit Tokenizer(const Vocab& v) : vocab_(v) {}

    // 最长匹配切分，未收录字符退化为字节 token，保证可逆
    std::vector<int> encode(const std::string& raw) const;
    std::string decode(const std::vector<int>& ids, bool skip_special = true) const;
    const Vocab& vocab() const { return vocab_; }

private:
    const Vocab& vocab_;
};

// 从语料构建词表（离线，一次性；产物冻结）
struct VocabBuildOptions {
    std::vector<std::string> corpus_files;
    std::string words_file;  // 可选：外部词表（每行一个词），给了就不再从 n-gram 里挑词
    int max_chars = 3200;
    int max_words = 2200;
    int max_token_cps = 4;
    int min_word_freq = 24;
};

bool build_vocab(const VocabBuildOptions& opt, Vocab& out, std::string* err);

}  // namespace zy