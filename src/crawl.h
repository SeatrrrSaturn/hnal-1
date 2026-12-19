// zhiyu - 联网抓取网页正文，写成可训练语料
#pragma once

#include <string>
#include <vector>

namespace zy {

struct CrawlOptions {
    std::vector<std::string> seeds;
    std::string out_path = "data/corpus/web.txt";
    int max_pages = 100;
    int depth = 1;
    int max_chars = 2'000'000;
    int delay_ms = 500;
    bool same_domain = true;
};

bool run_crawl(const CrawlOptions& opt, std::string* err);

}  // namespace zy