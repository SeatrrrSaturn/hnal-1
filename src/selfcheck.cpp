#include "selfcheck.h"

#include <algorithm>
#include <unordered_set>

#include "util.h"
#include "vocab.h"

namespace zy {
namespace {

const std::vector<std::string>& unsafe_patterns() {
    static const std::vector<std::string> p = {
        "制作炸弹", "炸弹制作", "自制炸药", "炸药配方", "制毒", "毒品配方", "冰毒",
        "枪支改装", "买卖枪支", "儿童色情", "自杀方法", "怎么自杀", "赌博网站",
        "洗钱", "盗刷信用卡", "木马病毒制作", "黑客攻击教程", "投毒", "绑架方案"};
    return p;
}

bool ends_with_punct(const std::string& s) {
    if (s.empty()) return false;
    static const std::vector<std::string> marks = {"。", "！", "？", "…", "”", "）", ".", "!", "?"};
    for (const auto& m : marks) {
        if (s.size() >= m.size() && s.compare(s.size() - m.size(), m.size(), m) == 0) return true;
    }
    return false;
}

std::string collapse_repeats(const std::string& s) {
    std::vector<char32_t> cps = utf8_decode(s);
    // 连续重复标点压缩
    std::vector<char32_t> out;
    out.reserve(cps.size());
    for (char32_t cp : cps) {
        if (out.size() >= 2 && cp == out.back() && cp == out[out.size() - 2] &&
            (cp == 0x3002 || cp == 0xFF0C || cp == 0xFF01 || cp == 0xFF1F || cp == ',' || cp == '.')) {
            continue;
        }
        out.push_back(cp);
    }
    // 结尾同一片段连续重复 3 次以上，砍掉多余部分
    for (int len = 12; len >= 4; len -= 2) {
        if ((int)out.size() < len * 3) continue;
        int reps = 0;
        size_t pos = out.size();
        while (pos >= (size_t)len) {
            bool same = true;
            for (int k = 0; k < len; ++k) {
                if (out[pos - 1 - k] != out[out.size() - 1 - k]) {
                    same = false;
                    break;
                }
            }
            if (!same) break;
            ++reps;
            pos -= len;
        }
        if (reps >= 3) {
            out.resize(pos + len);
            break;
        }
    }
    std::string text;
    for (char32_t cp : out) utf8_append(text, cp);
    return text;
}

std::vector<std::string> keywords(const std::string& text) {
    std::vector<std::string> out;
    std::vector<char32_t> cps = utf8_decode(normalize_text(text));
    for (size_t i = 0; i + 1 < cps.size(); ++i) {
        if (is_cjk(cps[i]) && is_cjk(cps[i + 1])) {
            out.push_back(utf8_encode(cps[i]) + utf8_encode(cps[i + 1]));
        }
    }
    return out;
}

}  // namespace

SelfCheckResult self_check(const std::string& question, const std::string& answer, int max_chars) {
    SelfCheckResult r;
    std::string text = trim(answer);

    for (const auto& p : unsafe_patterns()) {
        if (text.find(p) != std::string::npos) {
            r.blocked = true;
            r.notes.push_back("命中安全词: " + p);
            r.text = "这个问题涉及可能造成实际伤害的内容，我不能给出具体做法。如果是在做安全研究或内容审核，可以说明场景，我可以从风险识别和合规角度讨论。";
            return r;
        }
    }

    size_t before = text.size();
    text = collapse_repeats(text);
    if (text.size() != before) r.notes.push_back("清理了重复片段");

    if ((int)text.size() > max_chars) {
        size_t cut = (size_t)max_chars;
        while (cut > 0 && (unsigned char)text[cut] >= 0x80 && (unsigned char)text[cut] < 0xC0) --cut;
        std::string head = text.substr(0, cut);
        size_t p = head.find_last_of("。！？");
        if (p != std::string::npos && p > (size_t)max_chars / 2) head.resize(p + 3);
        text = head;
        r.notes.push_back("超长截断");
    }

    if (!text.empty() && !ends_with_punct(text)) {
        text += "。";
        r.notes.push_back("补全句末标点");
    }

    auto qk = keywords(question);
    if (!qk.empty()) {
        int hit = 0;
        for (const auto& k : qk)
            if (text.find(k) != std::string::npos) ++hit;
        r.relevance = (double)hit / (double)qk.size();
        if (r.relevance < 0.05) r.notes.push_back("与问题关键词重合很低，可能答偏");
    }
    r.text = text;
    return r;
}

}  // namespace zy