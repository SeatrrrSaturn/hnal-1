#include "crawl.h"

#include <windows.h>
#include <winhttp.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <thread>
#include <unordered_set>

#include "util.h"

namespace zy {
namespace {

std::wstring widen(const std::string& s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, 0);
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}

std::string narrow(const std::wstring& w) {
    if (w.empty()) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, 0);
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

std::string gbk_to_utf8(const std::string& s) {
    if (s.empty()) return s;
    int n = MultiByteToWideChar(936, 0, s.data(), (int)s.size(), nullptr, 0);
    if (n <= 0) return s;
    std::wstring w(n, 0);
    MultiByteToWideChar(936, 0, s.data(), (int)s.size(), w.data(), n);
    return narrow(w);
}

bool http_get(const std::string& url, const std::string& ua, std::string& body, std::string& ctype,
              std::string* err) {
    std::wstring wurl = widen(url);
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    uc.dwSchemeLength = (DWORD)-1;
    uc.dwHostNameLength = (DWORD)-1;
    uc.dwUrlPathLength = (DWORD)-1;
    uc.dwExtraInfoLength = (DWORD)-1;
    if (!WinHttpCrackUrl(wurl.c_str(), (DWORD)wurl.size(), 0, &uc)) {
        if (err) *err = "URL 解析失败";
        return false;
    }
    std::wstring host(uc.lpszHostName, uc.dwHostNameLength);
    std::wstring path(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (uc.dwExtraInfoLength) path.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);

    HINTERNET session = WinHttpOpen(L"zhiyu-crawler/1.0", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                    WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!session) {
        if (err) *err = "WinHttpOpen 失败";
        return false;
    }
    WinHttpSetTimeouts(session, 15000, 15000, 20000, 30000);
    HINTERNET conn = WinHttpConnect(session, host.c_str(), uc.nPort, 0);
    if (!conn) {
        WinHttpCloseHandle(session);
        if (err) *err = "连接失败";
        return false;
    }
    DWORD flags = uc.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET req = WinHttpOpenRequest(conn, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                       WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!req) {
        WinHttpCloseHandle(conn);
        WinHttpCloseHandle(session);
        if (err) *err = "请求创建失败";
        return false;
    }
    std::wstring headers =
        L"Accept: text/html,application/xhtml+xml\r\nAccept-Language: zh-CN,zh;q=0.9\r\nUser-Agent: " +
        widen(ua) + L"\r\n";
    BOOL ok = WinHttpSendRequest(req, headers.c_str(), (DWORD)-1L, nullptr, 0, 0, 0);
    if (ok) ok = WinHttpReceiveResponse(req, nullptr);
    if (!ok) {
        WinHttpCloseHandle(req);
        WinHttpCloseHandle(conn);
        WinHttpCloseHandle(session);
        if (err) *err = "请求失败";
        return false;
    }
    wchar_t ct[256] = {0};
    DWORD ct_len = sizeof(ct) - sizeof(wchar_t);
    WinHttpQueryHeaders(req, WINHTTP_QUERY_CONTENT_TYPE, WINHTTP_HEADER_NAME_BY_INDEX, ct, &ct_len,
                        WINHTTP_NO_HEADER_INDEX);
    ctype = narrow(ct);

    body.clear();
    for (;;) {
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(req, &avail) || avail == 0) break;
        std::string buf(avail, 0);
        DWORD read = 0;
        if (!WinHttpReadData(req, buf.data(), avail, &read)) break;
        body.append(buf.data(), read);
        if (body.size() > 8u * 1024 * 1024) break;
    }
    WinHttpCloseHandle(req);
    WinHttpCloseHandle(conn);
    WinHttpCloseHandle(session);
    return !body.empty();
}

void remove_block(std::string& html, const std::string& tag) {
    // 先把整块用空格覆盖，长度不变，避免反复 erase 和重复 lowercase
    std::string lower = to_lower_ascii(html);
    std::string open = "<" + tag;
    std::string close = "</" + tag;
    size_t pos = 0;
    while (pos < lower.size()) {
        size_t a = lower.find(open, pos);
        if (a == std::string::npos) break;
        size_t b = lower.find(close, a);
        size_t end;
        if (b == std::string::npos) {
            end = html.size();
        } else {
            size_t gt = lower.find('>', b);
            end = (gt == std::string::npos) ? html.size() : gt + 1;
        }
        std::fill(html.begin() + a, html.begin() + end, ' ');
        pos = end;
    }
}

void decode_entities(std::string& s) {
    struct Ent {
        const char* k;
        const char* v;
    };
    static const Ent kEnts[] = {{"&nbsp;", " "}, {"&amp;", "&"},  {"&lt;", "<"}, {"&gt;", ">"},
                                {"&quot;", "\""}, {"&#39;", "'"}, {"&mdash;", "—"}, {"&ldquo;", "“"},
                                {"&rdquo;", "”"}};
    for (const auto& e : kEnts) {
        size_t p = 0;
        while ((p = s.find(e.k, p)) != std::string::npos) {
            s.replace(p, std::strlen(e.k), e.v);
            p += std::strlen(e.v);
        }
    }
    // 数字实体 &#123; / &#x4e2d;
    for (size_t p = 0; (p = s.find("&#", p)) != std::string::npos;) {
        size_t semi = s.find(';', p);
        if (semi == std::string::npos || semi - p > 10) {
            p += 2;
            continue;
        }
        std::string num = s.substr(p + 2, semi - p - 2);
        char32_t cp = 0;
        bool ok = false;
        if (!num.empty() && (num[0] == 'x' || num[0] == 'X')) {
            cp = (char32_t)strtoul(num.c_str() + 1, nullptr, 16);
            ok = cp > 0 && cp < 0x110000;
        } else {
            cp = (char32_t)strtoul(num.c_str(), nullptr, 10);
            ok = cp > 0 && cp < 0x110000;
        }
        if (!ok) {
            p += 2;
            continue;
        }
        std::string u = utf8_encode(cp);
        s.replace(p, semi - p + 1, u);
        p += u.size();
    }
}

std::string strip_tags(const std::string& html) {
    std::string out;
    out.reserve(html.size());
    bool in_tag = false;
    for (size_t i = 0; i < html.size(); ++i) {
        char c = html[i];
        if (c == '<') {
            // 块级标签换行
            size_t j = i + 1;
            std::string name;
            while (j < html.size() && (isalnum((unsigned char)html[j]))) name.push_back((char)tolower(html[j++]));
            static const char* kBlock[] = {"p", "div", "br", "li", "tr", "h1", "h2", "h3",
                                           "h4", "h5", "h6", "section", "article", "td"};
            for (const char* b : kBlock)
                if (name == b) {
                    out.push_back('\n');
                    break;
                }
            in_tag = true;
            continue;
        }
        if (c == '>') {
            in_tag = false;
            continue;
        }
        if (!in_tag) out.push_back(c);
    }
    return out;
}

std::string html_to_text(const std::string& html, std::string& title) {
    std::string h = html;
    // 标题
    std::string lower = to_lower_ascii(h);
    size_t t1 = lower.find("<title");
    if (t1 != std::string::npos) {
        size_t t2 = h.find('>', t1);
        size_t t3 = lower.find("</title", t2);
        if (t2 != std::string::npos && t3 != std::string::npos && t3 > t2)
            title = trim(h.substr(t2 + 1, t3 - t2 - 1));
    }
    decode_entities(title);
    remove_block(h, "script");
    remove_block(h, "style");
    remove_block(h, "head");
    remove_block(h, "noscript");
    remove_block(h, "svg");
    remove_block(h, "nav");
    remove_block(h, "footer");
    decode_entities(h);
    std::string text = strip_tags(h);

    std::string out;
    std::string line;
    auto flush = [&]() {
        std::string s = trim(line);
        line.clear();
        if (s.size() < 12) return;
        std::string compact;
        bool space = false;
        for (char c : s) {
            if (c == ' ' || c == '\t' || c == '\r') {
                space = true;
                continue;
            }
            if (space && !compact.empty()) compact.push_back(' ');
            space = false;
            compact.push_back(c);
        }
        int cjk = 0;
        for (char32_t cp : utf8_decode(compact))
            if (is_cjk(cp)) ++cjk;
        if (cjk < 15) return;  // 导航、栏目标题这类短行直接丢掉
        if (compact.find("责任编辑") != std::string::npos ||
            compact.find("版权声明") != std::string::npos ||
            compact.find("京ICP") != std::string::npos)
            return;
        out += compact;
        out.push_back('\n');
    };
    for (char c : text) {
        if (c == '\n')
            flush();
        else
            line.push_back(c);
    }
    flush();
    return trim(out);
}

// 正文段落计数：一次 decode 全文，按 \n 切行统计，避免逐行 substr 的 O(n²) 拷贝
int long_line_count(const std::string& text) {
    int n = 0, c = 0;
    for (char32_t cp : utf8_decode(text)) {
        if (cp == '\n') {
            if (c >= 20) ++n;
            c = 0;
        } else if (is_cjk(cp)) {
            ++c;
        }
    }
    if (c >= 20) ++n;
    return n;
}

bool looks_gbk(const std::string& body, const std::string& ctype) {
    std::string ct = to_lower_ascii(ctype);
    size_t p = ct.find("charset=");
    if (p != std::string::npos) {
        std::string v = ct.substr(p + 8, 24);
        if (v.find("gb") != std::string::npos) return true;
        if (v.find("utf") != std::string::npos) return false;
    }
    std::string head = to_lower_ascii(body.substr(0, 4096));
    size_t m = head.find("<meta");
    while (m != std::string::npos) {
        size_t e = head.find('>', m);
        if (e == std::string::npos) break;
        std::string tag = head.substr(m, e - m);
        size_t c = tag.find("charset");
        if (c != std::string::npos) {
            std::string v = tag.substr(c, 60);
            if (v.find("gb") != std::string::npos) return true;
            if (v.find("utf") != std::string::npos) return false;
        }
        m = head.find("<meta", e);
    }
    return false;
}

bool article_like(const std::string& url) {
    std::string u = to_lower_ascii(url);
    if (u.find(".html") != std::string::npos || u.find(".htm") != std::string::npos ||
        u.find(".shtml") != std::string::npos)
        return u.size() > 40;
    return false;
}

std::string url_host(const std::string& url) {
    size_t p = url.find("://");
    if (p == std::string::npos) return "";
    size_t e = url.find('/', p + 3);
    return url.substr(p + 3, e == std::string::npos ? std::string::npos : e - p - 3);
}

// 注册域：people.com.cn 下所有子域算同一站
std::string url_domain(const std::string& url) {
    std::string host = url_host(url);
    std::vector<std::string> parts = split(host, '.');
    if (parts.size() <= 2) return host;
    std::string tld2 = parts[parts.size() - 2] + "." + parts.back();
    if (tld2 == "com.cn" || tld2 == "gov.cn" || tld2 == "org.cn" || tld2 == "net.cn" ||
        tld2 == "edu.cn")
        return parts[parts.size() - 3] + "." + tld2;
    return tld2;
}

std::string url_scheme(const std::string& url) {
    size_t p = url.find("://");
    return p == std::string::npos ? "http" : url.substr(0, p);
}

std::string strip_fragment(const std::string& url) {
    std::string s = url;
    size_t p = s.find('#');
    if (p != std::string::npos) s.erase(p);
    while (!s.empty() && s.back() == ' ') s.pop_back();
    return s;
}

std::string resolve_url(const std::string& base, const std::string& href) {
    std::string h = trim(href);
    if (h.empty() || h[0] == '#') return "";
    std::string lower = to_lower_ascii(h);
    if (starts_with(lower, "javascript:") || starts_with(lower, "mailto:") ||
        starts_with(lower, "tel:") || starts_with(lower, "data:"))
        return "";
    if (starts_with(lower, "http://") || starts_with(lower, "https://")) return strip_fragment(h);
    if (starts_with(h, "//")) return strip_fragment(url_scheme(base) + ":" + h);
    std::string scheme = url_scheme(base);
    std::string host = url_host(base);
    if (h[0] == '/') return strip_fragment(scheme + "://" + host + h);

    std::string dir = base;
    size_t q = dir.find_first_of("?#");
    if (q != std::string::npos) dir.erase(q);
    size_t slash = dir.rfind('/');
    if (slash != std::string::npos) dir.erase(slash + 1);
    std::string joined = dir + h;
    // 处理 ../ 与 ./
    std::vector<std::string> parts;
    size_t start = joined.find("://");
    std::string prefix;
    if (start != std::string::npos) {
        prefix = joined.substr(0, start + 3);
        joined = joined.substr(start + 3);
        size_t s2 = joined.find('/');
        if (s2 != std::string::npos) {
            prefix += joined.substr(0, s2);
            joined = joined.substr(s2);
        } else {
            prefix += joined;
            joined = "/";
        }
    }
    size_t i = 0;
    while (i <= joined.size()) {
        size_t j = joined.find('/', i);
        if (j == std::string::npos) j = joined.size();
        std::string seg = joined.substr(i, j - i);
        if (seg == "..") {
            if (!parts.empty()) parts.pop_back();
        } else if (!seg.empty() && seg != ".") {
            parts.push_back(seg);
        }
        i = j + 1;
        if (j == joined.size()) break;
    }
    std::string norm = prefix;
    for (const auto& p : parts) norm += "/" + p;
    if (norm.empty()) return "";
    return strip_fragment(norm);
}

std::vector<std::string> extract_links(const std::string& html, const std::string& base) {
    std::vector<std::string> out;
    std::string lower = to_lower_ascii(html);
    size_t p = 0;
    while ((p = lower.find("href", p)) != std::string::npos) {
        size_t eq = html.find('=', p);
        if (eq == std::string::npos) break;
        size_t q1 = html.find_first_of("\"'", eq);
        if (q1 == std::string::npos) break;
        char quote = html[q1];
        size_t q2 = html.find(quote, q1 + 1);
        if (q2 == std::string::npos) break;
        std::string href = html.substr(q1 + 1, q2 - q1 - 1);
        std::string abs = resolve_url(base, href);
        if (!abs.empty() && abs.size() < 300) out.push_back(abs);
        p = q2 + 1;
    }
    return out;
}

}  // namespace

bool run_crawl(const CrawlOptions& opt, std::string* err) {
    if (opt.seeds.empty()) {
        if (err) *err = "没有种子 URL";
        return false;
    }
    std::deque<std::pair<std::string, int>> article_q, other_q;
    std::unordered_set<std::string> seen;
    auto push = [&](const std::string& link, int d) {
        if (d > opt.depth) return;
        if (article_like(link))
            article_q.push_back({link, d});
        else
            other_q.push_back({link, d});
    };
    for (const auto& s : opt.seeds)
        if (!s.empty()) push(s, 0);

    std::string out;
    int pages = 0;
    size_t total = 0;
    const std::string ua =
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36 zhiyu-crawler";
    std::string seed_host = url_host(opt.seeds[0]);

    while ((!article_q.empty() || !other_q.empty()) && pages < opt.max_pages &&
           total < (size_t)opt.max_chars) {
        std::pair<std::string, int> cur;
        if (!article_q.empty()) {
            cur = article_q.front();
            article_q.pop_front();
        } else {
            cur = other_q.front();
            other_q.pop_front();
        }
        auto [url, depth] = cur;
        std::string norm = strip_fragment(url);
        if (!seen.insert(norm).second) continue;

        std::string body, ctype, e;
        if (!http_get(norm, ua, body, ctype, &e)) {
            ZY_WARN("抓取失败 %s: %s", norm.c_str(), e.c_str());
            continue;
        }
        std::string lower_ct = to_lower_ascii(ctype);
        if (lower_ct.find("text/html") == std::string::npos &&
            lower_ct.find("application/xhtml") == std::string::npos)
            continue;
        if (looks_gbk(body, ctype)) body = gbk_to_utf8(body);

        std::string title;
        std::string text = html_to_text(body, title);
        if (text.size() < 200 || long_line_count(text) < 3) continue;
        if (title.empty()) title = norm;
        out += title + "\n" + text + "\n\n";
        total += text.size();
        ++pages;
        ZY_INFO("第 %d 页 %s（%zu 字节）", pages, title.c_str(), text.size());

        std::string host = url_domain(norm);
        if (depth < opt.depth) {
            for (const auto& link : extract_links(body, norm)) {
                std::string h = url_domain(link);
                if (h.empty()) continue;
                if (opt.same_domain && h != host) continue;
                if (seen.find(link) != seen.end()) continue;
                push(link, depth + 1);
            }
        }
        if (opt.delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(opt.delay_ms));
    }

    if (out.empty()) {
        if (err) *err = "没有抓到可用正文";
        return false;
    }
    if (!write_file(opt.out_path, out, true)) {
        if (err) *err = "写入失败: " + opt.out_path;
        return false;
    }
    ZY_INFO("抓取 %d 页，写入 %zu 字节 -> %s", pages, out.size(), opt.out_path.c_str());
    (void)seed_host;
    return true;
}

}  // namespace zy