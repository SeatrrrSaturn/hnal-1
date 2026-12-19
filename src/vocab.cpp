#include "vocab.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace zy {

void Vocab::init_base() {
    tokens.clear();
    index.clear();
    tokens.resize(TOK_REG_BASE);
    tokens[TOK_PAD] = "<pad>";
    tokens[TOK_UNK] = "<unk>";
    tokens[TOK_BOS] = "<bos>";
    tokens[TOK_EOS] = "<eos>";
    tokens[TOK_SYSTEM] = "<system>";
    tokens[TOK_USER] = "<user>";
    tokens[TOK_ASSISTANT] = "<assistant>";
    tokens[TOK_CTX] = "<ctx>";
    tokens[TOK_ENDCTX] = "<endctx>";
    tokens[TOK_SPACE] = " ";
    for (int i = 0; i < 256; ++i) tokens[TOK_BYTE_BASE + i].clear();
    for (int i = TOK_REG_BASE; i < (int)tokens.size(); ++i)
        if (!tokens[i].empty()) index[tokens[i]] = i;
    max_token_cps = 1;
}

int Vocab::add_token(const std::string& text) {
    if (text.empty()) return -1;
    auto it = index.find(text);
    if (it != index.end()) return it->second;
    int id = (int)tokens.size();
    tokens.push_back(text);
    index[text] = id;
    int cps = (int)utf8_decode(text).size();
    if (cps > max_token_cps) max_token_cps = cps;
    return id;
}

const std::string& Vocab::token(int id) const {
    static const std::string empty;
    if (id < 0 || id >= (int)tokens.size()) return empty;
    return tokens[id];
}

int Vocab::find(const std::string& text) const {
    auto it = index.find(text);
    return it == index.end() ? -1 : it->second;
}

void Vocab::recompute_max_len() {
    max_token_cps = 1;
    for (int i = TOK_REG_BASE; i < (int)tokens.size(); ++i) {
        int cps = (int)utf8_decode(tokens[i]).size();
        if (cps > max_token_cps) max_token_cps = cps;
    }
}

bool Vocab::save(const std::string& path) const {
    std::string out;
    out.reserve(tokens.size() * 4);
    for (int i = TOK_REG_BASE; i < (int)tokens.size(); ++i) {
        out += tokens[i];
        out.push_back('\n');
    }
    return write_file(path, out);
}

bool Vocab::load(const std::string& path, Vocab& out, std::string* err) {
    std::string raw = read_file(path);
    if (raw.empty()) {
        if (err) *err = "词表文件为空或不存在: " + path;
        return false;
    }
    out.init_base();
    out.hash = fnv1a(raw);
    size_t pos = 0;
    int line_no = 0;
    while (pos <= raw.size()) {
        size_t nl = raw.find('\n', pos);
        if (nl == std::string::npos) nl = raw.size();
        std::string line = raw.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) {
            if (out.index.count(line)) {
                if (err) *err = fmt("词表第 %d 行重复 token", line_no + 1);
                return false;
            }
            out.add_token(line);
        }
        ++line_no;
        if (nl == raw.size()) break;
        pos = nl + 1;
    }
    out.recompute_max_len();
    return true;
}

// ---------------- 规范化 ----------------
std::string normalize_text(const std::string& raw) {
    std::vector<char32_t> cps = utf8_decode(raw);
    std::string out;
    out.reserve(raw.size());
    bool last_space = true;  // 去掉行首空格
    for (char32_t cp : cps) {
        // 全角 ASCII -> 半角
        if (cp >= 0xFF01 && cp <= 0xFF5E) cp -= 0xFEE0;
        if (cp == 0x3000) cp = ' ';
        if (cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') cp = ' ';
        if (cp < 0x20 || cp == 0x7F) continue;
        if (cp >= 'A' && cp <= 'Z') cp = cp - 'A' + 'a';
        // 合并连续空白
        if (cp == ' ') {
            if (last_space) continue;
            last_space = true;
        } else {
            last_space = false;
        }
        // 常见标点归一到词表里的写法
        if (cp == 0x2018 || cp == 0x2019) cp = '\'';
        if (cp == 0x201C || cp == 0x201D) cp = '"';
        utf8_append(out, cp);
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

// ---------------- 分词 ----------------
std::vector<int> Tokenizer::encode(const std::string& raw) const {
    const std::string text = normalize_text(raw);
    std::vector<int> ids;
    if (text.empty()) return ids;
    std::vector<char32_t> cps = utf8_decode(text);
    ids.reserve(cps.size());
    size_t i = 0;
    const int max_cp = std::max(1, vocab_.max_token_cps);
    std::string cand;
    while (i < cps.size()) {
        if (cps[i] == ' ') {
            ids.push_back(TOK_SPACE);
            ++i;
            continue;
        }
        int best = -1;
        size_t best_len = 0;
        cand.clear();
        int limit = std::min<int>(max_cp, (int)(cps.size() - i));
        for (int L = 1; L <= limit; ++L) {
            utf8_append(cand, cps[i + L - 1]);
            int id = vocab_.find(cand);
            if (id >= TOK_REG_BASE) {
                best = id;
                best_len = (size_t)L;
            }
        }
        if (best >= 0) {
            ids.push_back(best);
            i += best_len;
        } else {
            // 字节兜底：任何字符都能编码并原样还原
            std::string ch = utf8_encode(cps[i]);
            for (unsigned char b : ch) ids.push_back(TOK_BYTE_BASE + b);
            ++i;
        }
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
    std::string out;
    out.reserve(ids.size() * 3);
    for (int id : ids) {
        if (id < 0 || id >= vocab_.size()) continue;
        if (id >= TOK_BYTE_BASE && id < TOK_BYTE_BASE + 256) {
            out.push_back((char)(id - TOK_BYTE_BASE));
            continue;
        }
        if (id < TOK_REG_BASE) {
            if (id == TOK_SPACE) {
                out.push_back(' ');
            } else if (!skip_special) {
                out += vocab_.token(id);
            }
            continue;
        }
        out += vocab_.token(id);
    }
    return out;
}

// ---------------- 词表构建 ----------------
namespace {

inline uint64_t pack2(char32_t a, char32_t b) { return ((uint64_t)a << 21) | (uint64_t)b; }
inline uint64_t pack3(char32_t a, char32_t b, char32_t c) {
    return ((uint64_t)a << 42) | ((uint64_t)b << 21) | (uint64_t)c;
}
inline bool word_char(char32_t cp) { return is_cjk(cp) || is_ascii_word(cp); }

// 词表只收汉字、中文标点、全角符号和数字；{ } [ ] | = < > 这类结构符号一律不进表。
// 未收录的生僻字符仍由 256 个字节兜底 token 覆盖，encode/decode 依旧无损。
inline bool keep_char(char32_t cp) {
    if (is_cjk(cp)) return true;
    if (cp >= 0x3000 && cp <= 0x303F) return true;  // 中文标点
    // 全角标点：排除全角数字 FF10-FF19、全角字母 FF21-FF3A / FF41-FF5A
    if ((cp >= 0xFF01 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) ||
        (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65))
        return true;
    switch (cp) {
        case 0x2018: case 0x2019: case 0x201C: case 0x201D:
        case 0x2026: case 0x2014: case 0x2013: case 0x00B7:
            return true;
        default:
            return false;
    }
}

// 三字词如果以纯助词开头（的设、了什、着过……），基本都是跨词边界的碎片。
// 只收助词和语气词，不碰 为/之/因/所/可/会/能/不 这类能构成实词的领头字。
inline bool func_start(char32_t cp) {
    static const char32_t kSet[] = U"的了着过地得吗呢吧啊呀哦嗯乎者矣焉哉兮";
    for (const char32_t* p = kSet; *p; ++p)
        if (*p == cp) return true;
    return false;
}

struct WordStat {
    std::string text;
    uint64_t freq;
    double score;
};

}  // namespace

bool build_vocab(const VocabBuildOptions& opt, Vocab& out, std::string* err) {
    std::unordered_map<char32_t, uint64_t> char_freq;
    std::unordered_map<uint64_t, uint32_t> bigram, trigram;
    uint64_t total_chars = 0;

    for (const auto& path : opt.corpus_files) {
        std::string raw = read_file(path);
        if (raw.empty()) {
            ZY_WARN("跳过空语料文件: %s", path.c_str());
            continue;
        }
        std::string text = normalize_text(raw);
        std::vector<char32_t> cps = utf8_decode(text);
        for (char32_t cp : cps) {
            if (cp == ' ') continue;
            char_freq[cp]++;
            total_chars++;
        }
        for (size_t i = 0; i + 1 < cps.size(); ++i) {
            if (cps[i] == ' ' || cps[i + 1] == ' ') continue;
            if (!word_char(cps[i]) || !word_char(cps[i + 1])) continue;
            bigram[pack2(cps[i], cps[i + 1])]++;
        }
        for (size_t i = 0; i + 2 < cps.size(); ++i) {
            if (cps[i] == ' ' || cps[i + 1] == ' ' || cps[i + 2] == ' ') continue;
            if (!word_char(cps[i]) || !word_char(cps[i + 1]) || !word_char(cps[i + 2])) continue;
            trigram[pack3(cps[i], cps[i + 1], cps[i + 2])]++;
        }
        ZY_INFO("词表统计: %s (%zu 字符)", path.c_str(), cps.size());
    }
    if (char_freq.empty()) {
        if (err) *err = "语料为空，无法构建词表";
        return false;
    }

    // 1) 常用单字，按频次降序、码点升序，保证可复现
    std::vector<std::pair<char32_t, uint64_t>> chars(char_freq.begin(), char_freq.end());
    std::sort(chars.begin(), chars.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    out.init_base();
    int char_budget = std::min<int>(opt.max_chars, (int)chars.size());
    for (int i = 0; i < char_budget; ++i) {
        char32_t cp = chars[i].first;
        if (!keep_char(cp)) continue;
        if (chars[i].second < 2 && !(cp < 0x80)) continue;
        out.add_token(utf8_encode(cp));
    }
    int base_chars = out.regular_count();

    // 2a) 外部词表优先：jieba 等分词器给的整词，质量比原始 n-gram 干净
    if (!opt.words_file.empty()) {
        std::string raw = read_file(opt.words_file);
        if (raw.empty()) {
            if (err) *err = "词表文件为空或不存在: " + opt.words_file;
            return false;
        }
        int added = 0;
        size_t pos = 0;
        while (pos < raw.size() && added < opt.max_words) {
            size_t nl = raw.find('\n', pos);
            if (nl == std::string::npos) nl = raw.size();
            std::string w = trim(raw.substr(pos, nl - pos));
            pos = nl + 1;
            if (w.empty() || w[0] == '#') continue;
            if (out.find(w) >= 0) continue;
            out.add_token(w);
            ++added;
        }
        out.recompute_max_len();
        ZY_INFO("词表: %d 单字 + %d 外部词 + 266 基础 = %d", base_chars, added, out.size());
        return true;
    }

    // 2) 高频二字/三字词，按 频次 × 长度权重 排序
    std::vector<WordStat> words;
    words.reserve(bigram.size() + trigram.size());
    auto collect = [&](const std::unordered_map<uint64_t, uint32_t>& m, int n, uint64_t min_freq) {
        for (const auto& kv : m) {
            if (kv.second < min_freq) continue;
            char32_t a = (char32_t)((kv.first >> (21 * (n - 1))) & 0x1FFFFF);
            char32_t b = (char32_t)((kv.first >> (21 * (n - 2))) & 0x1FFFFF);
            char32_t c = (char32_t)(kv.first & 0x1FFFFF);
            std::string s;
            utf8_append(s, a);
            utf8_append(s, b);
            if (n == 3) utf8_append(s, c);
            // 整词必须都是汉字，且每个字在语料里出现够多，避免把生僻字或数字串锁进词表
            bool ok = true;
            char32_t cs[3] = {a, b, c};
            for (int k = 0; k < n; ++k) {
                if (!is_cjk(cs[k])) {
                    ok = false;
                    break;
                }
                auto it = char_freq.find(cs[k]);
                if (it == char_freq.end() || it->second < 3) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            if (n == 3 && func_start(a)) continue;
            // 点互信息：只留下“这两个/三个字抱团出现”的候选，
            // 像“的一”“是一”“员会”这种纯边界组合的 PMI 接近 0，会被挡掉
            double fa = (double)char_freq[a], fb = (double)char_freq[b];
            double expected = fa * fb / (double)total_chars;
            if (n == 3) expected *= (double)char_freq[c] / (double)total_chars;
            double pmi = std::log2((double)kv.second / std::max(1.0, expected));
            if (pmi < (n == 2 ? 1.5 : 2.0)) continue;
            double score = (double)kv.second * (n == 2 ? 1.0 : 1.6);
            words.push_back({s, kv.second, score});
        }
    };
    collect(bigram, 2, (uint64_t)opt.min_word_freq);
    collect(trigram, 3, (uint64_t)opt.min_word_freq);
    std::sort(words.begin(), words.end(), [](const WordStat& a, const WordStat& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.freq != b.freq) return a.freq > b.freq;
        return a.text < b.text;
    });

    int added = 0;
    for (const auto& w : words) {
        if (added >= opt.max_words) break;
        if (out.find(w.text) >= 0) continue;
        out.add_token(w.text);
        ++added;
    }
    out.recompute_max_len();

    ZY_INFO("词表: %d 单字 + %d 词 + 266 基础 = %d，语料 %llu 字", base_chars, added,
            out.size(), (unsigned long long)total_chars);
    return true;
}

}  // namespace zy