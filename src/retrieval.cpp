#include "retrieval.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>

#include "util.h"
#include "vocab.h"

#ifdef _WIN32
#include <windows.h>
#include <winhttp.h>
#endif

namespace zy {
namespace {

const std::unordered_set<std::string>& stop_phrases() {
    static const std::unordered_set<std::string> s = {
        "帮我", "请问", "问一下", "一下", "我想知道", "告诉我", "麻烦", "谢谢", "你好",
        "能不能", "可以", "请", "帮我查", "查一下", "介绍一下", "讲讲", "说说"};
    return s;
}

std::vector<std::string> search_tokens(const std::string& text) {
    std::vector<std::string> out;
    std::vector<char32_t> cps = utf8_decode(normalize_text(text));
    std::string word;
    auto flush = [&]() {
        if (!word.empty()) {
            out.push_back(word);
            word.clear();
        }
    };
    for (size_t i = 0; i < cps.size(); ++i) {
        char32_t cp = cps[i];
        if (is_ascii_word(cp)) {
            word.push_back((char)cp);
            continue;
        }
        flush();
        if (is_cjk(cp)) {
            out.push_back(utf8_encode(cp));
            if (i + 1 < cps.size() && is_cjk(cps[i + 1])) {
                std::string bg = utf8_encode(cp) + utf8_encode(cps[i + 1]);
                out.push_back(bg);
            }
        }
    }
    flush();
    return out;
}

double authority_boost(const std::string& url) {
    double b = 0.0;
    if (url.find("gov.cn") != std::string::npos) b += 2.0;
    if (url.find("edu.cn") != std::string::npos) b += 1.2;
    if (url.find("wikipedia.org") != std::string::npos) b += 1.5;
    if (url.find("xinhuanet.com") != std::string::npos) b += 1.0;
    if (url.find("people.com.cn") != std::string::npos) b += 1.0;
    return b;
}

double recency_boost(const std::string& date) {
    if (date.size() < 4) return 0.0;
    int year = std::atoi(date.substr(0, 4).c_str());
    if (year <= 0) return 0.0;
    if (year >= 2025) return 1.0;
    if (year >= 2023) return 0.6;
    if (year >= 2020) return 0.3;
    return 0.0;
}

// ---------- 极简 JSON 字段提取（够用即可） ----------
bool parse_json_string(const std::string& s, size_t& i, std::string& out) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            switch (e) {
                case 'n': out.push_back('\n'); break;
                case 't': out.push_back('\t'); break;
                case 'r': out.push_back('\r'); break;
                case 'u': {
                    if (i + 4 <= s.size()) {
                        unsigned cp = (unsigned)std::strtoul(s.substr(i, 4).c_str(), nullptr, 16);
                        i += 4;
                        if (cp < 0x80) {
                            out.push_back((char)cp);
                        } else {
                            utf8_append(out, (char32_t)cp);
                        }
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    o += fmt("\\u%04x", c);
                } else {
                    o.push_back((char)c);
                }
        }
    }
    return o;
}

std::string http_post_json(const std::string& url, const std::string& body,
                           const std::string& api_key, std::string* err) {
#ifdef _WIN32
    std::wstring wurl(url.begin(), url.end());
    URL_COMPONENTS uc;
    std::memset(&uc, 0, sizeof(uc));
    uc.dwStructSize = sizeof(uc);
    wchar_t host[256] = {0}, path[2048] = {0};
    uc.lpszHostName = host;
    uc.dwHostNameLength = 255;
    uc.lpszUrlPath = path;
    uc.dwUrlPathLength = 2047;
    if (!WinHttpCrackUrl(wurl.c_str(), 0, 0, &uc)) {
        if (err) *err = "URL 解析失败";
        return {};
    }
    HINTERNET session = WinHttpOpen(L"zhiyu/1.0", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                    WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!session) {
        if (err) *err = "WinHttpOpen 失败";
        return {};
    }
    HINTERNET connect = WinHttpConnect(session, host, uc.nPort, 0);
    if (!connect) {
        WinHttpCloseHandle(session);
        if (err) *err = "连接搜索服务失败";
        return {};
    }
    DWORD flags = uc.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET request = WinHttpOpenRequest(connect, L"POST", path, nullptr, WINHTTP_NO_REFERER,
                                           WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!request) {
        WinHttpCloseHandle(connect);
        WinHttpCloseHandle(session);
        if (err) *err = "创建 HTTP 请求失败";
        return {};
    }
    std::wstring headers = L"Content-Type: application/json\r\n";
    if (!api_key.empty()) headers += L"Authorization: Bearer " + std::wstring(api_key.begin(), api_key.end()) + L"\r\n";
    BOOL ok = WinHttpSendRequest(request, headers.c_str(), (DWORD)-1L, (LPVOID)body.data(),
                                 (DWORD)body.size(), (DWORD)body.size(), 0);
    if (!ok) ok = WinHttpSendRequest(request, headers.c_str(), (DWORD)-1L, (LPVOID)body.data(),
                                    (DWORD)body.size(), (DWORD)body.size(), 0);
    std::string resp;
    if (ok) ok = WinHttpReceiveResponse(request, nullptr);
    if (ok) {
        DWORD avail = 0;
        do {
            avail = 0;
            if (!WinHttpQueryDataAvailable(request, &avail) || avail == 0) break;
            std::string buf(avail, '\0');
            DWORD read = 0;
            if (!WinHttpReadData(request, buf.data(), avail, &read)) break;
            buf.resize(read);
            resp += buf;
        } while (avail > 0);
    } else if (err) {
        *err = fmt("HTTP 请求失败 (%lu)", GetLastError());
    }
    WinHttpCloseHandle(request);
    WinHttpCloseHandle(connect);
    WinHttpCloseHandle(session);
    return resp;
#else
    (void)url;
    (void)body;
    (void)api_key;
    if (err) *err = "当前平台未编译 HTTP 支持";
    return {};
#endif
}

std::vector<Doc> parse_search_response(const std::string& body) {
    std::vector<Doc> docs;
    size_t pos = 0;
    while (true) {
        size_t t = body.find("\"title\"", pos);
        if (t == std::string::npos) break;
        size_t i = t + 7;
        while (i < body.size() && (body[i] == ' ' || body[i] == ':')) ++i;
        std::string title;
        if (!parse_json_string(body, i, title)) break;
        auto grab = [&](const char* key) {
            size_t p = body.find(key, i);
            if (p == std::string::npos || p > i + 4000) return std::string();
            size_t j = p + std::strlen(key);
            while (j < body.size() && (body[j] == ' ' || body[j] == ':')) ++j;
            std::string v;
            parse_json_string(body, j, v);
            return v;
        };
        Doc d;
        d.title = title;
        d.url = grab("\"url\"");
        d.text = grab("\"snippet\"");
        if (d.text.empty()) d.text = grab("\"content\"");
        d.date = grab("\"date\"");
        if (!d.text.empty()) docs.push_back(d);
        pos = i;
    }
    return docs;
}

}  // namespace

std::string rewrite_query(const std::string& question) {
    std::string q = normalize_text(question);
    for (const auto& w : stop_phrases()) {
        if (starts_with(q, w)) q = trim(q.substr(w.size()));
        if (q.size() > w.size() && q.compare(q.size() - w.size(), w.size(), w) == 0)
            q = trim(q.substr(0, q.size() - w.size()));
    }
    auto tail_is = [&](const char* suffix) {
        size_t n = std::strlen(suffix);
        return q.size() >= n && q.compare(q.size() - n, n, suffix) == 0;
    };
    while (!q.empty() && (q.back() == '?' || tail_is("？") || tail_is("。"))) {
        if (q.back() == '?') {
            q.pop_back();
        } else if (tail_is("？")) {
            q.resize(q.size() - 3);
        } else {
            q.resize(q.size() - 3);
        }
    }
    return trim(q);
}

std::vector<Doc> load_local_docs(const std::string& dir) {
    std::vector<Doc> docs;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return docs;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file()) continue;
        if (entry.path().extension() != ".txt") continue;
        std::string raw = read_file(entry.path().string());
        if (raw.empty()) continue;
        Doc d;
        size_t nl = raw.find('\n');
        if (nl != std::string::npos) {
            d.title = trim(raw.substr(0, nl));
            d.text = trim(raw.substr(nl + 1));
        } else {
            d.title = entry.path().stem().string();
            d.text = raw;
        }
        d.url = "local:" + entry.path().filename().string();
        if (d.text.size() > 4000) d.text.resize(4000);
        docs.push_back(std::move(d));
    }
    std::sort(docs.begin(), docs.end(), [](const Doc& a, const Doc& b) { return a.title < b.title; });
    return docs;
}

std::vector<Doc> search_local(const std::string& query, const std::vector<Doc>& docs, int top_k) {
    std::vector<Doc> out;
    if (docs.empty()) return out;
    auto q = search_tokens(query);
    if (q.empty()) return out;
    std::unordered_set<std::string> qset(q.begin(), q.end());

    std::vector<std::unordered_map<std::string, int>> tf(docs.size());
    std::unordered_map<std::string, int> df;
    std::vector<int> len(docs.size(), 0);
    double avg = 0;
    for (size_t i = 0; i < docs.size(); ++i) {
        auto toks = search_tokens(docs[i].title + " " + docs[i].text);
        len[i] = (int)toks.size();
        avg += len[i];
        for (const auto& t : toks) tf[i][t]++;
        for (const auto& kv : tf[i])
            if (qset.count(kv.first)) df[kv.first]++;
    }
    avg /= (double)docs.size();
    const double k1 = 1.5, b = 0.75, N = (double)docs.size();
    for (size_t i = 0; i < docs.size(); ++i) {
        double score = 0;
        for (const auto& term : qset) {
            auto it = tf[i].find(term);
            if (it == tf[i].end()) continue;
            double f = it->second;
            double idf = std::log(1.0 + (N - df[term] + 0.5) / (df[term] + 0.5));
            score += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * len[i] / (avg + 1e-9)));
        }
        score += authority_boost(docs[i].url) * 0.4 + recency_boost(docs[i].date) * 0.2;
        if (score > 0.2) {
            Doc d = docs[i];
            d.score = score;
            out.push_back(std::move(d));
        }
    }
    std::sort(out.begin(), out.end(), [](const Doc& a, const Doc& b) { return a.score > b.score; });
    if ((int)out.size() > top_k) out.resize(top_k);
    return out;
}

std::vector<Doc> retrieve(const std::string& question, const RetrievalConfig& cfg,
                          std::vector<std::string>* trace) {
    std::vector<Doc> docs;
    if (!cfg.enabled) return docs;
    std::string q = rewrite_query(question);
    if (q.empty()) q = question;
    if (trace) trace->push_back("检索词: " + q);

    if (!cfg.endpoint.empty()) {
        std::string body = fmt("{\"query\":\"%s\",\"top_k\":%d}", json_escape(q).c_str(), cfg.top_k);
        std::string err;
        std::string resp = http_post_json(cfg.endpoint, body, cfg.api_key, &err);
        if (!resp.empty()) {
            docs = parse_search_response(resp);
            if (trace) trace->push_back(fmt("联网检索返回 %zu 条", docs.size()));
        } else if (trace && !err.empty()) {
            trace->push_back("联网检索失败: " + err + "，回退本地资料");
        }
    }
    if (docs.empty()) {
        auto local = load_local_docs(cfg.docs_dir);
        docs = search_local(q, local, cfg.top_k);
        if (trace) trace->push_back(fmt("本地资料命中 %zu 条", docs.size()));
    }
    // 过滤空文本 + 去重
    std::unordered_set<std::string> seen;
    std::vector<Doc> filtered;
    for (auto& d : docs) {
        if (d.text.empty()) continue;
        std::string key = d.url + "|" + d.title;
        if (!seen.insert(key).second) continue;
        filtered.push_back(std::move(d));
        if ((int)filtered.size() >= cfg.top_k) break;
    }
    return filtered;
}

std::string build_context_block(const std::vector<Doc>& docs, int max_chars) {
    if (docs.empty()) return {};
    std::string out = "参考资料：\n";
    int used = 0;
    int idx = 0;
    for (const auto& d : docs) {
        if (used >= max_chars) break;
        std::string piece = fmt("[%d] %s", ++idx, d.title.c_str());
        if (!d.url.empty()) piece += "（" + d.url + "）";
        piece += "\n" + d.text + "\n";
        if ((int)piece.size() > max_chars - used) piece.resize(std::max(0, max_chars - used));
        out += piece;
        used += (int)piece.size();
    }
    return out;
}

}  // namespace zy