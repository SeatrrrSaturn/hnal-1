#!/usr/bin/env python3
"""用 jieba 从语料里切词，产出干净的候选词表（每行一个词）。

用法: python tools/build_wordlist.py <语料> <输出> [数量]
"""
import collections
import re
import sys

import jieba
from opencc import OpenCC

CC = OpenCC("t2s")
CJK_WORD = re.compile(r"^[\u4e00-\u9fff]{2,4}$")


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    src, out = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 2200
    with open(src, encoding="utf-8") as f:
        text = f.read()
    cnt = collections.Counter()
    for w in jieba.cut(text):
        w = CC.convert(w.strip())
        if CJK_WORD.match(w):
            cnt[w] += 1
    picked = [w for w, c in cnt.most_common() if c >= 20][:limit]
    with open(out, "w", encoding="utf-8") as f:
        for w in picked:
            f.write(w + "\n")
    print(f"候选词 {len(cnt)} 个，写出 {len(picked)} 个 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())