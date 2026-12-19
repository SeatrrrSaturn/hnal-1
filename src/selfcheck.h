// zhiyu - 输出自检：跑题检测、去重、收尾、安全过滤
#pragma once

#include <string>
#include <vector>

namespace zy {

struct SelfCheckResult {
    std::string text;
    bool blocked = false;
    std::vector<std::string> notes;
    double relevance = 1.0;  // 问题关键词覆盖率，粗略的跑题指标
};

SelfCheckResult self_check(const std::string& question, const std::string& answer,
                           int max_chars = 1200);

}  // namespace zy