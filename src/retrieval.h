// zhiyu - 联网/本地检索：改写查询、筛选材料、拼入上下文（只影响本轮 prompt）
#pragma once

#include <string>
#include <vector>

namespace zy {

struct Doc {
    std::string title;
    std::string url;
    std::string text;
    std::string date;
    double score = 0.0;
};

struct RetrievalConfig {
    bool enabled = false;
    std::string docs_dir = "data/docs";
    std::string endpoint;  // 形如 https://host/search ，返回 {"results":[{title,url,snippet,date}]}
    std::string api_key;
    int top_k = 3;
    int max_context_chars = 900;
};

// 读取本地资料库（每个 .txt 第一行当标题，其余为正文）
std::vector<Doc> load_local_docs(const std::string& dir);

// 查询改写：去掉客套与疑问壳，留关键词
std::string rewrite_query(const std::string& question);

// 主入口：有 endpoint 走 HTTP，否则本地 BM25；返回过滤排序后的材料
std::vector<Doc> retrieve(const std::string& question, const RetrievalConfig& cfg,
                          std::vector<std::string>* trace = nullptr);

std::string build_context_block(const std::vector<Doc>& docs, int max_chars);

// BM25（本地资料）
std::vector<Doc> search_local(const std::string& query, const std::vector<Doc>& docs, int top_k);

}  // namespace zy