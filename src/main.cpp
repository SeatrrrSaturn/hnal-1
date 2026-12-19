// hnal-1 - 命令行入口
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#include <fcntl.h>
#include <io.h>
#endif

#include "chat.h"
#include "crawl.h"
#include "model.h"
#include "trainer.h"
#include "vocab.h"

using namespace zy;

namespace {

#ifdef _WIN32
std::string wide_to_utf8(const wchar_t* w) {
    int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 1) return {};
    std::string s((size_t)len - 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), len, nullptr, nullptr);
    return s;
}

// 直接取 UTF-16 命令行，避免中文参数被按 ANSI 代码页截断
std::vector<std::string> native_args() {
    int argc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::vector<std::string> out;
    if (!wargv) return out;
    for (int i = 0; i < argc; ++i) out.push_back(wide_to_utf8(wargv[i]));
    LocalFree(wargv);
    return out;
}

bool read_line_utf8(std::string& out) {
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    if (!GetConsoleMode(h, &mode)) {
        if (!std::getline(std::cin, out)) return false;
        out = trim(out);
        return true;
    }
    wchar_t buf[4096];
    DWORD n = 0;
    if (!ReadConsoleW(h, buf, 4095, &n, nullptr)) return false;
    while (n > 0 && (buf[n - 1] == L'\r' || buf[n - 1] == L'\n')) --n;
    buf[n] = 0;
    out = wide_to_utf8(buf);
    return true;
}

bool stdin_is_console() {
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    return GetConsoleMode(h, &mode) != 0;
}
#else
std::vector<std::string> native_args() { return {}; }
bool read_line_utf8(std::string& out) {
    if (!std::getline(std::cin, out)) return false;
    out = trim(out);
    return true;
}
bool stdin_is_console() { return isatty(0) != 0; }
#endif

struct Args {
    std::vector<std::string> pos;
    std::vector<std::pair<std::string, std::string>> kv;

    Args() = default;

    Args(const std::vector<std::string>& argv, size_t start) {
        for (size_t i = start; i < argv.size(); ++i) {
            const std::string& s = argv[i];
            if (s.size() > 2 && s[0] == '-' && s[1] == '-') {
                std::string key = s.substr(2);
                std::string val;
                size_t eq = key.find('=');
                if (eq != std::string::npos) {
                    val = key.substr(eq + 1);
                    key = key.substr(0, eq);
                } else if (i + 1 < argv.size() && !(argv[i + 1].size() > 2 && argv[i + 1][0] == '-' &&
                                                    argv[i + 1][1] == '-')) {
                    val = argv[++i];
                } else {
                    val = "1";
                }
                kv.emplace_back(key, val);
            } else {
                pos.push_back(s);
            }
        }
    }
    bool has(const std::string& k) const {
        for (auto& p : kv)
            if (p.first == k) return true;
        return false;
    }
    std::string get(const std::string& k, const std::string& def = "") const {
        for (auto it = kv.rbegin(); it != kv.rend(); ++it)
            if (it->first == k) return it->second;
        return def;
    }
    int geti(const std::string& k, int def) const {
        std::string v = get(k);
        return v.empty() ? def : std::atoi(v.c_str());
    }
    float getf(const std::string& k, float def) const {
        std::string v = get(k);
        return v.empty() ? def : (float)std::atof(v.c_str());
    }
};

std::string g_root = ".";

bool is_absolute_path(const std::string& p) {
    return p.size() > 1 && (p[0] == '/' || p[0] == '\\' || p[1] == ':');
}

std::string join_path(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    std::string s = (std::filesystem::path(a) / b).string();
#ifdef _WIN32
    std::replace(s.begin(), s.end(), '/', '\\');
#endif
    return s;
}

// 默认路径先看当前目录，再看 exe 所在的项目根目录，从任何 CWD 调用都能找到文件
std::string resolve_path(const std::string& p) {
    std::error_code ec;
    if (is_absolute_path(p)) return p;
    if (std::filesystem::exists(p, ec)) return p;
    return join_path(g_root, p);
}

std::string arg_path(const Args& a, const char* key, const char* def) {
    return resolve_path(a.get(key, def));
}

std::string strip_quotes(std::string s) {
    s = trim(s);
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') ||
                          (s.front() == '\'' && s.back() == '\''))) {
        s = trim(s.substr(1, s.size() - 2));
    }
    return s;
}

bool is_valid_utf8(const std::string& s) {
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { ++i; continue; }
        int len = 0;
        char32_t cp = 0;
        if ((c >> 5) == 0x6) { len = 2; cp = c & 0x1F; }
        else if ((c >> 4) == 0xE) { len = 3; cp = c & 0x0F; }
        else if ((c >> 3) == 0x1E) { len = 4; cp = c & 0x07; }
        else return false;
        if (i + (size_t)len > n) return false;
        for (int k = 1; k < len; ++k) {
            unsigned char cc = (unsigned char)s[i + k];
            if ((cc >> 6) != 0x2) return false;
            cp = (cp << 6) | (cc & 0x3F);
        }
        if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) ||
            (len == 4 && (cp < 0x10000 || cp > 0x10FFFF)) ||
            (cp >= 0xD800 && cp <= 0xDFFF))
            return false;
        i += (size_t)len;
    }
    return true;
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (len <= 1) return {};
    std::wstring w((size_t)len - 1, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), len);
    return w;
}
std::filesystem::path fs_path(const std::string& p) { return std::filesystem::path(utf8_to_wide(p)); }
bool path_exists_u8(const std::string& p) {
    if (p.empty()) return false;
    DWORD a = GetFileAttributesW(utf8_to_wide(p).c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}
std::string read_file_u8(const std::string& p) {
    FILE* f = _wfopen(utf8_to_wide(p).c_str(), L"rb");
    if (!f) return {};
    std::string out;
    char buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    std::fclose(f);
    return out;
}
std::string current_dir_u8() {
    wchar_t buf[4096];
    DWORD n = GetCurrentDirectoryW(4096, buf);
    if (n == 0 || n >= 4096) return ".";
    return wide_to_utf8(buf);
}
std::vector<std::string> list_txt_in_dir(const std::string& dir) {
    std::vector<std::string> out;
    if (dir.empty()) return out;
    std::wstring pat = utf8_to_wide(dir);
    if (!pat.empty() && pat.back() != L'\\' && pat.back() != L'/') pat += L'\\';
    pat += L"*.txt";
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pat.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return out;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        std::string name = wide_to_utf8(fd.cFileName);
        if (name.empty()) continue;
        std::string slash = (dir.back() == '\\' || dir.back() == '/') ? "" : "\\";
        out.push_back(dir + slash + name);
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    return out;
}
std::string gbk_to_utf8(const std::string& raw) {
    if (raw.empty()) return {};
    int wn = MultiByteToWideChar(54936, 0, raw.data(), (int)raw.size(), nullptr, 0);
    if (wn <= 0) return {};
    std::wstring w((size_t)wn, L'\0');
    MultiByteToWideChar(54936, 0, raw.data(), (int)raw.size(), w.data(), wn);
    int un = WideCharToMultiByte(CP_UTF8, 0, w.data(), wn, nullptr, 0, nullptr, nullptr);
    if (un <= 0) return {};
    std::string out((size_t)un, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), wn, out.data(), un, nullptr, nullptr);
    return out;
}
std::string utf16_to_utf8(const std::string& raw, bool big_endian) {
    size_t n = (raw.size() - 2) / 2;
    std::wstring w(n, L'\0');
    for (size_t i = 0; i < n; ++i) {
        unsigned char a = (unsigned char)raw[2 + i * 2];
        unsigned char b = (unsigned char)raw[2 + i * 2 + 1];
        w[i] = big_endian ? (wchar_t)((a << 8) | b) : (wchar_t)((b << 8) | a);
    }
    int un = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)n, nullptr, 0, nullptr, nullptr);
    if (un <= 0) return {};
    std::string out((size_t)un, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)n, out.data(), un, nullptr, nullptr);
    return out;
}
#else
std::filesystem::path fs_path(const std::string& p) { return std::filesystem::path(p); }
bool path_exists_u8(const std::string& p) {
    std::error_code ec;
    return !p.empty() && std::filesystem::is_regular_file(p, ec);
}
std::string read_file_u8(const std::string& p) { return read_file(p); }
std::string current_dir_u8() {
    std::error_code ec;
    auto p = std::filesystem::current_path(ec);
    return ec ? "." : p.string();
}
std::vector<std::string> list_txt_in_dir(const std::string& dir) {
    std::vector<std::string> out;
    std::error_code ec;
    for (auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!e.is_regular_file(ec)) continue;
        if (e.path().extension() == ".txt") out.push_back(e.path().string());
    }
    return out;
}
#endif

// 把任意编码的 txt 规范成 UTF-8；enc 返回识别出的编码名
std::string normalize_to_utf8(const std::string& raw, std::string* enc) {
    if (raw.size() >= 3 && (unsigned char)raw[0] == 0xEF && (unsigned char)raw[1] == 0xBB &&
        (unsigned char)raw[2] == 0xBF) {
        if (enc) *enc = "UTF-8 (BOM)";
        return raw.substr(3);
    }
#ifdef _WIN32
    if (raw.size() >= 2 && (unsigned char)raw[0] == 0xFF && (unsigned char)raw[1] == 0xFE) {
        if (enc) *enc = "UTF-16 LE";
        return utf16_to_utf8(raw, false);
    }
    if (raw.size() >= 2 && (unsigned char)raw[0] == 0xFE && (unsigned char)raw[1] == 0xFF) {
        if (enc) *enc = "UTF-16 BE";
        return utf16_to_utf8(raw, true);
    }
#endif
    if (is_valid_utf8(raw)) {
        if (enc) *enc = "UTF-8";
        return raw;
    }
#ifdef _WIN32
    std::string g = gbk_to_utf8(raw);
    if (!g.empty()) {
        if (enc) *enc = "GBK/GB18030";
        return g;
    }
#endif
    if (enc) *enc = "UTF-8";
    return raw;
}

// 列出当前目录和语料目录里的 txt，让用户挑一个；返回 UTF-8 路径，空串表示取消
std::string pick_txt_interactively() {
    std::vector<std::string> cands;
    auto add_dir = [&](const std::string& dir) {
        for (auto& p : list_txt_in_dir(dir)) {
            if (std::find(cands.begin(), cands.end(), p) == cands.end()) cands.push_back(p);
        }
    };
    add_dir(current_dir_u8());
    add_dir(join_path(g_root, "data/corpus"));
    add_dir(join_path(g_root, "data"));

    // 大的排前面（语料更足），太小（<1KB）的跳过
    std::vector<std::pair<size_t, std::string>> rows;
    for (auto& p : cands) {
        std::error_code ec;
        auto sz = (size_t)std::filesystem::file_size(fs_path(p), ec);
        if (ec || sz < 1024) continue;
        rows.emplace_back(sz, p);
    }
    std::sort(rows.begin(), rows.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    if (rows.size() > 40) rows.resize(40);

    if (!rows.empty()) {
        std::printf("可选的 txt 文件：\n");
        for (size_t i = 0; i < rows.size(); ++i) {
            std::printf("  %2zu) %8.2f MB  %s\n", i + 1, rows[i].first / 1048576.0,
                        rows[i].second.c_str());
        }
    } else {
        std::printf("当前目录和 data/corpus 下没有找到 txt 文件。\n");
    }
    std::printf("\n输入编号，或直接粘贴/拖入 txt 文件路径（回车取消）：");
    std::fflush(stdout);
    std::string line;
    if (!read_line_utf8(line)) return {};
    line = trim(line);
    if (line.empty()) return {};
    bool all_digits = true;
    for (char c : line)
        if (c < '0' || c > '9') all_digits = false;
    if (all_digits) {
        int idx = std::atoi(line.c_str());
        if (idx >= 1 && (size_t)idx <= rows.size()) return rows[(size_t)idx - 1].second;
        std::printf("编号无效。\n");
        return {};
    }
    return strip_quotes(line);
}

void set_infer_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#else
    (void)n;
#endif
}

const std::map<std::string, std::vector<std::string>>& command_flags() {
    static const std::map<std::string, std::vector<std::string>> m = {
        {"vocab", {"corpus", "out", "chars", "words", "words-file", "min-freq"}},
        {"train", {"vocab", "data", "steps", "batch", "seq", "d-model", "layers", "heads", "d-ff",
                   "lr", "wd", "warmup", "log-every", "save-every", "threads", "max-tokens", "out",
                   "resume"}},
        {"learn", {"txt", "vocab", "steps", "batch", "seq", "lr", "wd", "warmup", "log-every",
                   "save-every", "threads", "max-tokens", "out", "no-resume"}},
        {"crawl", {"urls", "out", "max-pages", "depth", "max-chars", "delay", "all-domains"}},
        {"chat", {"model", "vocab", "max-new", "temp", "top-p", "top-k", "rep", "web", "docs",
                  "endpoint", "api-key", "top-docs", "debug", "no-stream", "greedy", "seed",
                  "threads"}},
        {"ask", {"model", "vocab", "max-new", "temp", "top-p", "top-k", "rep", "web", "docs",
                 "endpoint", "api-key", "top-docs", "debug", "no-stream", "greedy", "seed",
                 "threads"}},
        {"tokenize", {"vocab"}},
        {"info", {"model", "vocab"}},
        {"eval", {"model", "vocab", "data", "max-tokens", "seq", "threads"}},
        {"gradcheck", {}},
    };
    return m;
}

bool check_flags(const std::string& cmd, const Args& a) {
    auto it = command_flags().find(cmd);
    if (it == command_flags().end()) return true;
    for (const auto& kv : a.kv) {
        if (kv.first == "help") continue;
        bool ok = false;
        for (const auto& f : it->second)
            if (f == kv.first) {
                ok = true;
                break;
            }
        if (!ok) {
            std::fprintf(stderr, "未知参数 --%s\n用 hnal-1 help %s 查看支持的参数。\n",
                         kv.first.c_str(), cmd.c_str());
            return false;
        }
    }
    return true;
}

void print_help() {
    std::printf(
        "hnal-1 - 纯 C++ 命令行语言模型（离线训练 + 在线推理）\n\n"
        "直接运行 hnal-1 进入对话。用法: hnal-1 <命令> [参数]\n\n"
        "命令:\n"
        "  train       训练模型（离线，改权重，结束后冻结）\n"
        "  learn       选一个 txt 文件，用它续训当前模型\n"
        "  chat        交互对话（在线，只做前向）\n"
        "  ask         单次提问，可管道传问题\n"
        "  crawl       抓网页正文，生成可训练语料\n"
        "  vocab       构建固定词表\n"
        "  tokenize    查看一句话怎么切成 token\n"
        "  info        打印模型结构与词表校验\n"
        "  eval        在语料上算交叉熵\n"
        "  gradcheck   数值梯度检查\n\n"
        "通用参数: --help 查看命令帮助；--version 看版本\n"
        "例: hnal-1 help train    hnal-1 ask \"什么是光合作用\"\n\n"
        "训练与推理共用同一张固定词表；推理阶段不改权重，检索材料只拼进本轮上下文。\n");
}

void print_command_help(const std::string& cmd) {
    if (cmd == "train") {
        std::printf(
            "hnal-1 train --data 语料1,语料2 [--vocab vocab/vocab.txt] [--out models/base.bin]\n"
            "   [--steps 10000] [--batch 8] [--seq 128] [--d-model 96] [--layers 4] [--heads 4]\n"
            "   [--d-ff 384] [--lr 0.002] [--wd 0.01] [--warmup 200] [--threads 4]\n"
            "   [--max-tokens 12000000] [--log-every 100] [--save-every 500]\n"
            "   [--resume models/base.bin]\n"
            "升级 --resume 时，--steps 表示再训练多少步，不是总步数。\n");
    } else if (cmd == "learn") {
        std::printf(
            "hnal-1 learn [文件.txt] [--steps N] [--lr 5e-4] [--batch 8] [--seq 128]\n"
            "   [--threads N] [--max-tokens N] [--save-every 100] [--log-every 10]\n"
            "   [--out models/base.bin] [--vocab vocab/vocab.txt] [--no-resume]\n"
            "不给文件时列出当前目录与 data/corpus 里的 txt，输入编号或拖入路径即可。\n"
            "自动识别 UTF-8 / UTF-16 / GBK(GB18030) 编码；默认续训 models/base.bin，\n"
            "原权重会备份为 models/base.backup.bin，--steps 不给时按文本长度自动定。\n");
    } else if (cmd == "chat") {
        std::printf(
            "hnal-1 chat [--model models/base.bin] [--vocab vocab/vocab.txt]\n"
            "   [--temp 0.8] [--top-k 40] [--top-p 0.9] [--rep 1.15] [--max-new 96]\n"
            "   [--greedy] [--web] [--docs data/docs] [--debug] [--seed N] [--threads 4]\n"
            "对话内命令: /help /reset /temp /top-k /top-p /rep /greedy /search /debug /stats /exit\n");
    } else if (cmd == "ask") {
        std::printf(
            "hnal-1 ask \"问题\" [--model ...] [--vocab ...] [--temp 0.8] [--top-k 40] [--top-p 0.9]\n"
            "   [--rep 1.15] [--max-new 96] [--greedy] [--web] [--docs data/docs]\n"
            "   [--debug] [--no-stream] [--seed N] [--threads 4]\n"
            "不给问题时从标准输入读一行，可配合管道。\n");
    } else if (cmd == "crawl") {
        std::printf(
            "hnal-1 crawl --urls tools/seeds.txt [--out data/corpus/web.txt]\n"
            "   [--max-pages 300] [--depth 2] [--max-chars 2000000] [--delay 150] [--all-domains]\n"
            "种子也可以是逗号分隔的 URL 或直接写在命令后面。\n");
    } else if (cmd == "vocab") {
        std::printf(
            "hnal-1 vocab build --corpus 语料1,语料2 --out vocab/vocab.txt\n"
            "   [--chars 3200] [--words 2200] [--words-file vocab/words.txt] [--min-freq 24]\n");
    } else if (cmd == "tokenize") {
        std::printf("hnal-1 tokenize \"一段文本\" [--vocab vocab/vocab.txt]\n");
    } else if (cmd == "info") {
        std::printf("hnal-1 info [--model models/base.bin] [--vocab vocab/vocab.txt]\n");
    } else if (cmd == "eval") {
        std::printf(
            "hnal-1 eval --data 语料1,语料2 [--model models/base.bin] [--vocab vocab/vocab.txt]\n"
            "   [--max-tokens 200000] [--seq 128] [--threads 4]\n");
    } else if (cmd == "gradcheck") {
        std::printf("hnal-1 gradcheck\n");
    } else {
        print_help();
    }
}

ChatOptions chat_options_from(const Args& a) {
    ChatOptions opt;
    opt.model_path = arg_path(a, "model", "models/base.bin");
    opt.vocab_path = arg_path(a, "vocab", "vocab/vocab.txt");
    opt.max_new = a.geti("max-new", 96);
    opt.stream = !a.has("no-stream");
    opt.web = a.has("web");
    opt.debug = a.has("debug");
    opt.sample.greedy = a.has("greedy");
    opt.sample.temperature = a.getf("temp", 0.8f);
    opt.sample.top_p = a.getf("top-p", 0.9f);
    opt.sample.top_k = a.geti("top-k", 40);
    opt.sample.repetition_penalty = a.getf("rep", 1.15f);
    opt.seed = std::strtoull(a.get("seed", "0").c_str(), nullptr, 10);
    opt.threads = a.geti("threads", 4);
    opt.retrieval.enabled = opt.web;
    opt.retrieval.docs_dir = arg_path(a, "docs", "data/docs");
    opt.retrieval.endpoint = a.get("endpoint", "");
    opt.retrieval.api_key = a.get("api-key", "");
    opt.retrieval.top_k = a.geti("top-docs", 3);
    return opt;
}

int cmd_vocab(const Args& a) {
    std::string sub = a.pos.empty() ? "" : a.pos[0];
    if (sub != "build") {
        std::fprintf(stderr, "用法: hnal-1 vocab build --corpus ... --out vocab/vocab.txt\n");
        return 1;
    }
    Args b = a;  // build 之后的参数已解析在 kv 中
    VocabBuildOptions opt;
    std::string corpus = b.get("corpus", "data/corpus/wiki.txt");
    for (auto p : split(corpus, ',')) {
        if (p.empty()) continue;
        p = resolve_path(p);
        opt.corpus_files.push_back(p);
    }
    opt.max_chars = b.geti("chars", 3200);
    opt.max_words = b.geti("words", 2200);
    opt.min_word_freq = b.geti("min-freq", 24);
    opt.words_file = b.has("words-file") ? resolve_path(b.get("words-file")) : "";
    Vocab vocab;
    std::string err;
    if (!build_vocab(opt, vocab, &err)) {
        std::fprintf(stderr, "构建词表失败: %s\n", err.c_str());
        return 1;
    }
    std::string out = resolve_path(b.get("out", "vocab/vocab.txt"));
    if (!vocab.save(out)) {
        std::fprintf(stderr, "写入词表失败: %s\n", out.c_str());
        return 1;
    }
    // 重新读入，确认 hash 与落盘一致
    Vocab check;
    if (!Vocab::load(out, check, &err)) {
        std::fprintf(stderr, "校验词表失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("词表已冻结: %s\n", out.c_str());
    std::printf("token 总数: %d（其中常规词 %d）  最大词长: %d 字  hash: %016llx\n", check.size(),
                check.regular_count(), check.max_token_cps, (unsigned long long)check.hash);
    return 0;
}

int cmd_train(const Args& a) {
    TrainOptions opt;
    opt.vocab_path = arg_path(a, "vocab", "vocab/vocab.txt");
    std::string data = a.get("data", "");
    if (data.empty() && !a.pos.empty()) data = strip_quotes(a.pos[0]);
    if (data.empty()) data = "data/corpus/wiki.txt";
    for (auto p : split(data, ',')) {
        if (p.empty()) continue;
        p = resolve_path(p);
        if (!std::filesystem::exists(p)) {
            std::fprintf(stderr, "语料不存在: %s\n", p.c_str());
            return 1;
        }
        opt.data_files.push_back(p);
    }
    opt.out = resolve_path(a.get("out", "models/base.bin"));
    opt.resume = a.has("resume") ? resolve_path(a.get("resume")) : "";
    opt.steps = a.geti("steps", 1500);
    opt.batch = a.geti("batch", 8);
    opt.seq = a.geti("seq", 128);
    opt.warmup = a.geti("warmup", 100);
    opt.log_every = a.geti("log-every", 10);
    opt.save_every = a.geti("save-every", 200);
    opt.threads = a.geti("threads", 0);
    opt.max_tokens = a.geti("max-tokens", 8000000);
    opt.lr = a.getf("lr", 3e-3f);
    opt.weight_decay = a.getf("wd", 0.01f);
    opt.cfg.d_model = a.geti("d-model", 128);
    opt.cfg.n_layers = a.geti("layers", 4);
    opt.cfg.n_heads = a.geti("heads", 4);
    opt.cfg.d_ff = a.geti("d-ff", 512);

    TrainReport report;
    std::string err;
    if (!run_training(opt, &report, &err)) {
        std::fprintf(stderr, "训练失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("\n训练结束: %d 步，用时 %.1f 分钟，验证 loss %.4f\n", report.steps,
                report.seconds / 60.0, report.val_loss);
    std::printf("权重已冻结: %s\n", opt.out.c_str());
    return 0;
}

// 选一个 txt 文件继续训练当前模型：自动识别编码、自动备份旧权重、自动定步数
int cmd_learn(const Args& a) {
    TrainOptions opt;
    opt.vocab_path = arg_path(a, "vocab", "vocab/vocab.txt");
    std::string out = resolve_path(a.get("out", "models/base.bin"));

    std::string txt;
    if (!a.pos.empty()) txt = a.pos[0];
    if (txt.empty() && a.has("txt")) txt = a.get("txt");
    txt = strip_quotes(txt);
    if (txt.empty()) {
        if (!stdin_is_console()) {
            std::fprintf(stderr, "用法: hnal-1 learn [文件.txt] [--steps N] [--lr 5e-4]\n");
            return 1;
        }
        txt = pick_txt_interactively();
        if (txt.empty()) {
            std::printf("已取消。\n");
            return 0;
        }
    }
    if (!path_exists_u8(txt)) {
        std::string r = resolve_path(txt);
        if (path_exists_u8(r)) txt = r;
    }
    if (!path_exists_u8(txt)) {
        std::fprintf(stderr, "文件不存在: %s\n", txt.c_str());
        return 1;
    }

    std::string raw = read_file_u8(txt);
    if (raw.empty()) {
        std::fprintf(stderr, "文件为空或无法读取: %s\n", txt.c_str());
        return 1;
    }
    std::string enc;
    std::string text = normalize_to_utf8(raw, &enc);
    text.erase(std::remove(text.begin(), text.end(), '\0'), text.end());
    if (text.size() < 2000) {
        std::fprintf(stderr, "文本太短（%zu 字符），至少需要 2000 字符才能训练。\n", text.size());
        return 1;
    }

    // 统一写一份 ASCII 路径的 UTF-8 临时语料，避开中文路径和编码问题
    Vocab vocab;
    std::string err;
    if (!Vocab::load(opt.vocab_path, vocab, &err)) {
        std::fprintf(stderr, "加载词表失败: %s\n", err.c_str());
        return 1;
    }
    Tokenizer tok(vocab);
    auto ids = tok.encode(text);
    size_t ntok = ids.size();
    if (ntok < 600) {
        std::fprintf(stderr, "文本太短（%zu token），至少需要约 600 token 才能训练。\n", ntok);
        return 1;
    }

    std::string corpus_dir = join_path(g_root, "data/corpus");
    std::error_code ec;
    std::filesystem::create_directories(fs_path(corpus_dir), ec);
    std::string data_path = join_path(
        corpus_dir, fmt("learn_%08llx.txt", (unsigned long long)(fnv1a(txt) & 0xffffffffull)));
    if (!write_file(data_path, text)) {
        std::fprintf(stderr, "写入转换后的语料失败: %s\n", data_path.c_str());
        return 1;
    }

    size_t nchars = utf8_decode(text).size();
    std::printf("文件: %s\n", txt.c_str());
    std::printf("编码: %s  |  %zu 字  |  %zu token\n", enc.c_str(), nchars, ntok);

    int batch = a.geti("batch", 8);
    int seq = a.geti("seq", 128);
    int steps = a.geti("steps", 0);
    if (steps <= 0) {
        steps = (int)((double)ntok * 2.0 / (double)(batch * seq) + 0.5);
        steps = std::max(40, std::min(steps, 2500));
        std::printf("自动步数: %d（约 2 轮）\n", steps);
    }

    opt.out = out;
    std::string bak;
    if (!a.has("no-resume")) {
        if (!path_exists_u8(out)) {
            std::fprintf(stderr, "找不到可续训的模型: %s\n", out.c_str());
            std::fprintf(stderr, "先 hnal-1 train 训练底模，或加 --no-resume 从头训。\n");
            return 1;
        }
        std::filesystem::path op = fs_path(out);
        std::filesystem::path bp =
            op.parent_path() / (op.stem().string() + ".backup" + op.extension().string());
        bak = bp.string();
        std::filesystem::copy_file(op, bp, std::filesystem::copy_options::overwrite_existing,
                                   ec);
        if (ec) {
            std::fprintf(stderr, "警告: 备份旧权重失败: %s\n", ec.message().c_str());
            bak.clear();
        } else {
            std::printf("已备份原权重: %s\n", bak.c_str());
        }
        opt.resume = out;
    } else {
        opt.cfg.d_model = a.geti("d-model", 128);
        opt.cfg.n_layers = a.geti("layers", 6);
        opt.cfg.n_heads = a.geti("heads", 8);
        opt.cfg.d_ff = a.geti("d-ff", 512);
    }

    opt.data_files.push_back(data_path);
    opt.steps = steps;
    opt.batch = batch;
    opt.seq = seq;
    opt.warmup = a.geti("warmup", std::max(5, std::min(60, steps / 10)));
    opt.log_every = a.geti("log-every", 10);
    opt.save_every = a.geti("save-every", std::max(10, std::min(100, steps)));
    opt.threads = a.geti("threads", 0);
    opt.max_tokens = a.geti("max-tokens", 20000000);
    opt.lr = a.getf("lr", 5e-4f);
    opt.weight_decay = a.getf("wd", 0.01f);
    opt.log_csv = join_path(g_root, "models/learn_log.csv");

    std::printf("续训 %s  |  %d 步  batch %d  seq %d  lr %.1e\n", opt.resume.empty() ? "（从头）" : opt.resume.c_str(),
                steps, batch, seq, opt.lr);
    std::printf("训练完成后自动写回: %s\n\n", opt.out.c_str());
    std::fflush(stdout);

    TrainReport report;
    if (!run_training(opt, &report, &err)) {
        std::fprintf(stderr, "训练失败: %s\n", err.c_str());
        std::fprintf(stderr, "原权重未被覆盖%s。\n", bak.empty() ? "" : "，备份可用");
        return 1;
    }
    std::printf("\n训练结束: %d 步，用时 %.1f 分钟，验证 loss %.4f\n", report.steps,
                report.seconds / 60.0, report.val_loss);
    std::printf("权重已冻结: %s\n", opt.out.c_str());
    if (!bak.empty()) std::printf("旧权重备份: %s\n", bak.c_str());
    return 0;
}

void print_banner(const ChatEngine& eng) {
    const auto& cfg = eng.model().cfg;
    std::printf("hnal-1  |  %s\n", cfg.describe().c_str());
    std::printf("参数量 %.2fM  词表 %d  ctx %d  权重只读\n", eng.model().num_params() / 1e6,
                eng.vocab().size(), cfg.max_seq);
    std::printf("命令: /help /reset /temp 0.8 /top-k 40 /top-p 0.9 /rep 1.15 /greedy /search on|off /debug /stats /exit\n\n");
}

bool starts_with(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }

int cmd_chat(const Args& a) {
    ChatOptions opt = chat_options_from(a);
    set_infer_threads(opt.threads);
    ChatEngine eng;
    std::string err;
    if (!eng.init(opt, &err)) {
        std::fprintf(stderr, "加载失败: %s\n", err.c_str());
        std::fprintf(stderr, "检查 --model / --vocab 是否指向正确文件。\n");
        return 1;
    }
    print_banner(eng);

    std::string line;
    while (true) {
        std::printf("你 > ");
        std::fflush(stdout);
        if (!read_line_utf8(line)) break;
        line = trim(line);
        if (line.empty()) continue;

        if (starts_with(line, "/")) {
            auto& s = eng.options_mut().sample;
            if (line == "/exit" || line == "/quit") break;
            if (line == "/help") { print_banner(eng); continue; }
            if (line == "/reset" || line == "/clear") {
                eng.reset();
                std::printf("会话已清空。\n");
                continue;
            }
            if (starts_with(line, "/temp")) {
                std::string v = trim(line.substr(5));
                if (!v.empty()) s.temperature = (float)std::atof(v.c_str());
                s.greedy = false;
                std::printf("temperature = %.2f\n", s.temperature);
                continue;
            }
            if (starts_with(line, "/top-k")) {
                std::string v = trim(line.substr(6));
                if (!v.empty()) s.top_k = std::atoi(v.c_str());
                std::printf("top-k = %d\n", s.top_k);
                continue;
            }
            if (starts_with(line, "/top-p")) {
                std::string v = trim(line.substr(6));
                if (!v.empty()) s.top_p = (float)std::atof(v.c_str());
                std::printf("top-p = %.2f\n", s.top_p);
                continue;
            }
            if (starts_with(line, "/rep")) {
                std::string v = trim(line.substr(4));
                if (!v.empty()) s.repetition_penalty = (float)std::atof(v.c_str());
                std::printf("repetition = %.2f\n", s.repetition_penalty);
                continue;
            }
            if (starts_with(line, "/greedy")) {
                std::string v = trim(line.substr(7));
                if (v == "on") s.greedy = true;
                else if (v == "off") s.greedy = false;
                else s.greedy = !s.greedy;
                std::printf("greedy = %s\n", s.greedy ? "on" : "off");
                continue;
            }
            if (starts_with(line, "/search") || starts_with(line, "/web")) {
                size_t n = starts_with(line, "/search") ? 7 : 4;
                std::string v = trim(line.substr(n));
                auto& r = eng.options_mut().retrieval;
                if (v == "on") r.enabled = true;
                else if (v == "off") r.enabled = false;
                else r.enabled = !r.enabled;
                eng.options_mut().web = r.enabled;
                std::printf("联网检索 = %s（资料目录 %s）\n", r.enabled ? "on" : "off",
                            r.docs_dir.c_str());
                continue;
            }
            if (line == "/debug") {
                eng.options_mut().debug = !eng.options_mut().debug;
                std::printf("debug = %s\n", eng.options_mut().debug ? "on" : "off");
                continue;
            }
            if (line == "/stats") {
                std::printf("模型 %s\n", eng.options().model_path.c_str());
                std::printf("%s\n", eng.model().cfg.describe().c_str());
                std::printf("采样 temp %.2f  top-k %d  top-p %.2f  rep %.2f  greedy %s\n",
                            s.temperature, s.top_k, s.top_p, s.repetition_penalty,
                            s.greedy ? "on" : "off");
                std::printf("检索 %s  |  历史轮数 %zu\n", eng.options().web ? "on" : "off",
                            eng.history_size());
                continue;
            }
            std::printf("未知命令 %s，输入 /help 查看。\n", line.c_str());
            continue;
        }

        std::printf("AI > ");
        std::vector<std::string> trace;
        eng.answer(line, &trace);
        if (!eng.options().debug && !trace.empty()) std::printf("  %s\n", trace.back().c_str());
    }
    std::printf("\n");
    return 0;
}

int cmd_ask(const Args& a) {
    std::string question;
    for (size_t i = 0; i < a.pos.size(); ++i) {
        if (i) question += " ";
        question += a.pos[i];
    }
    if (question.empty()) {
        if (stdin_is_console()) {
            std::printf("问题 > ");
            std::fflush(stdout);
            std::string line;
            if (read_line_utf8(line)) question = trim(line);
        } else {
            std::string line, all;
            while (read_line_utf8(line)) {
                if (!all.empty()) all += "\n";
                all += line;
                if (all.size() > 4000) break;
            }
            question = trim(all);
        }
    }
    if (question.empty()) {
        std::fprintf(stderr, "用法: hnal-1 ask \"问题\"（也可以从标准输入读）\n");
        return 1;
    }
    ChatOptions opt = chat_options_from(a);
    set_infer_threads(opt.threads);
    ChatEngine eng;
    std::string err;
    if (!eng.init(opt, &err)) {
        std::fprintf(stderr, "加载失败: %s\n", err.c_str());
        return 1;
    }
    std::vector<std::string> trace;
    std::string ans = eng.answer(question, &trace);
    if (!opt.stream) std::printf("%s\n", ans.c_str());
    return 0;
}

int cmd_tokenize(const Args& a) {
    std::string text;
    for (size_t i = 0; i < a.pos.size(); ++i) {
        if (i) text += " ";
        text += a.pos[i];
    }
    if (text.empty()) {
        if (stdin_is_console()) {
            std::printf("文本 > ");
            std::fflush(stdout);
            std::string line;
            if (read_line_utf8(line)) text = trim(line);
        } else {
            std::string line, all;
            while (read_line_utf8(line)) {
                if (!all.empty()) all += "\n";
                all += line;
                if (all.size() > 4000) break;
            }
            text = trim(all);
        }
    }
    if (text.empty()) {
        std::fprintf(stderr, "用法: hnal-1 tokenize \"一段文本\"（也可以从标准输入读）\n");
        return 1;
    }
    std::string vocab_path = arg_path(a, "vocab", "vocab/vocab.txt");
    Vocab vocab;
    std::string err;
    if (!Vocab::load(vocab_path, vocab, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    Tokenizer tok(vocab);
    auto ids = tok.encode(text);
    std::printf("规范化: %s\n", normalize_text(text).c_str());
    std::printf("token 数: %zu\n", ids.size());
    for (int id : ids) {
        std::string piece = vocab.token(id);
        if (id >= TOK_BYTE_BASE && id < TOK_BYTE_BASE + 256) piece = fmt("<0x%02X>", id - TOK_BYTE_BASE);
        std::printf("  %6d  %s\n", id, piece.c_str());
    }
    std::printf("还原: %s\n", tok.decode(ids).c_str());
    return 0;
}

int cmd_info(const Args& a) {
    std::string model_path = arg_path(a, "model", "models/base.bin");
    std::string vocab_path = arg_path(a, "vocab", "vocab/vocab.txt");
    Model model;
    uint64_t vh = 0;
    std::string err;
    if (!model.load(model_path, &vh, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    Vocab vocab;
    bool vocab_ok = Vocab::load(vocab_path, vocab, &err);
    std::printf("模型: %s\n", model_path.c_str());
    std::printf("结构: %s\n", model.cfg.describe().c_str());
    std::printf("参数量: %.3fM\n", model.num_params() / 1e6);
    std::printf("训练步数: %lld\n", (long long)model.step);
    std::printf("词表: %s (%d tokens)\n", vocab_ok ? "已加载" : "缺失", vocab_ok ? vocab.size() : 0);
    std::printf("词表 hash: %016llx（模型记录 %016llx）%s\n", (unsigned long long)vocab.hash,
                (unsigned long long)vh, (vocab_ok && vocab.hash == vh) ? "匹配" : "不匹配");
    return 0;
}

int cmd_crawl(const Args& a) {
    CrawlOptions opt;
    std::string urls = a.get("urls", "");
    std::string seed_file = urls.empty() ? resolve_path("tools/seeds.txt") : resolve_path(urls);
    if (urls.empty() || file_exists(seed_file)) {
        if (urls.empty() && !file_exists(seed_file)) {
            std::fprintf(stderr, "没有种子。用 --urls tools/seeds.txt 或直接写 URL。\n");
            return 1;
        }
        for (const auto& line : split(read_file(seed_file), '\n')) {
            std::string s = trim(line);
            if (!s.empty() && s[0] != '#') opt.seeds.push_back(s);
        }
    } else {
        for (const auto& p : split(urls, ',')) {
            std::string s = trim(p);
            if (!s.empty()) opt.seeds.push_back(s);
        }
    }
    for (const auto& p : a.pos)
        if (starts_with(p, "http://") || starts_with(p, "https://")) opt.seeds.push_back(p);
    if (opt.seeds.empty()) {
        std::fprintf(stderr, "没有可用种子。\n");
        return 1;
    }

    opt.out_path = resolve_path(a.get("out", "data/corpus/web.txt"));
    opt.max_pages = a.geti("max-pages", 100);
    opt.depth = a.geti("depth", 1);
    opt.max_chars = a.geti("max-chars", 2000000);
    opt.delay_ms = a.geti("delay", 500);
    opt.same_domain = !a.has("all-domains");

    std::string err;
    if (!run_crawl(opt, &err)) {
        std::fprintf(stderr, "抓取失败: %s\n", err.c_str());
        return 1;
    }
    return 0;
}

int cmd_eval(const Args& a) {
    set_infer_threads(a.geti("threads", 4));
    std::string model_path = arg_path(a, "model", "models/base.bin");
    std::string vocab_path = arg_path(a, "vocab", "vocab/vocab.txt");
    Vocab vocab;
    Model model;
    uint64_t vh = 0;
    std::string err;
    if (!Vocab::load(vocab_path, vocab, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    if (!model.load(model_path, &vh, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    if (vh != 0 && vh != vocab.hash) {
        std::fprintf(stderr, "词表与模型不匹配（模型 %016llx，词表 %016llx）\n",
                     (unsigned long long)vh, (unsigned long long)vocab.hash);
        return 1;
    }
    if (model.cfg.vocab_size != vocab.size()) {
        std::fprintf(stderr, "词表大小 %d 与模型输出 %d 不一致\n", vocab.size(),
                     model.cfg.vocab_size);
        return 1;
    }
    Tokenizer tok(vocab);
    int max_tokens = a.geti("max-tokens", 200000);
    int seq = a.geti("seq", model.cfg.max_seq);
    seq = std::max(2, std::min(seq, model.cfg.max_seq));

    std::string data = a.get("data", "data/corpus/wiki.txt");
    std::vector<int> ids;
    ids.reserve((size_t)max_tokens + 1);
    for (auto p : split(data, ',')) {
        if (p.empty()) continue;
        p = resolve_path(p);
        if (!std::filesystem::exists(p)) {
            std::fprintf(stderr, "语料不存在: %s\n", p.c_str());
            return 1;
        }
        auto part = tok.encode(normalize_text(read_file(p)));
        size_t room = (size_t)max_tokens - ids.size();
        if (part.size() > room) part.resize(room);
        ids.insert(ids.end(), part.begin(), part.end());
        if ((int)ids.size() >= max_tokens) break;
    }
    if ((int)ids.size() < seq + 1) {
        std::fprintf(stderr, "语料太短：只有 %zu token，至少需要 %d\n", ids.size(), seq + 1);
        return 1;
    }

    double total = 0.0;
    int windows = 0;
    const double t0 = now_seconds();
    for (size_t off = 0; off + (size_t)seq + 1 <= ids.size(); off += (size_t)seq) {
        total += model.loss_only(ids.data() + off, seq + 1);
        ++windows;
        if (windows % 200 == 0) {
            std::printf("  %d 窗口  loss %.4f\r", windows, total / windows);
            std::fflush(stdout);
        }
    }
    double loss = total / std::max(1, windows);
    std::printf("\n平均交叉熵 %.4f  困惑度 %.2f  |  %d 个窗口 / %zu token / %.1fs\n", loss,
                std::exp(loss), windows, ids.size(), now_seconds() - t0);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::vector<std::string> argv_s;
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    argv_s = native_args();
    if (!argv_s.empty()) {
        std::filesystem::path exe(argv_s[0]);
        auto dir = exe.parent_path();
        if (dir.filename() == "build") g_root = dir.parent_path().string();
        else if (!dir.empty()) g_root = dir.string();
        argv_s.erase(argv_s.begin());  // 去掉 exe 路径
    }
#else
    for (int i = 1; i < argc; ++i) argv_s.push_back(argv[i]);
#endif
    if (argv_s.empty()) {
        if (std::filesystem::exists(resolve_path("models/base.bin"))) {
            Args none;
            return cmd_chat(none);
        }
        print_help();
        return 0;
    }
    std::string cmd = argv_s[0];
    Args rest(argv_s, 1);
    if (cmd == "--version" || cmd == "-v" || cmd == "version") {
        std::printf("hnal-1 0.3.0\n");
        return 0;
    }
    if (cmd == "help" || cmd == "--help" || cmd == "-h") {
        if (!rest.pos.empty()) print_command_help(rest.pos[0]);
        else print_help();
        return 0;
    }
    // hnal-1 --temp 0.5 这类写法直接进对话
    if (cmd.size() > 1 && cmd[0] == '-') {
        Args chat_args(argv_s, 0);
        if (!check_flags("chat", chat_args)) return 1;
        return cmd_chat(chat_args);
    }
    if (rest.has("help")) {
        print_command_help(cmd);
        return 0;
    }
    if (!check_flags(cmd, rest)) return 1;
    if (cmd == "vocab") return cmd_vocab(rest);
    if (cmd == "train") return cmd_train(rest);
    if (cmd == "learn") return cmd_learn(rest);
    if (cmd == "chat") return cmd_chat(rest);
    if (cmd == "ask") return cmd_ask(rest);
    if (cmd == "tokenize") return cmd_tokenize(rest);
    if (cmd == "crawl") return cmd_crawl(rest);
    if (cmd == "info") return cmd_info(rest);
    if (cmd == "eval") return cmd_eval(rest);
    if (cmd == "gradcheck") return run_gradcheck();
    std::fprintf(stderr, "未知命令: %s\n", cmd.c_str());
    print_help();
    return 1;
}