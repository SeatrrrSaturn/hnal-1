#!/usr/bin/env python3
"""语料体检：字数、脚本分布、结构符号残留。

用法: python tools/audit_corpus.py data/corpus/wiki.txt
"""
import re
import sys

CJK = re.compile(r"[\u4e00-\u9fff]")
KANA = re.compile(r"[\u3040-\u30ff]")
CYR = re.compile(r"[\u0400-\u04ff]")
LATIN = re.compile(r"[A-Za-z]")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    text = open(sys.argv[1], encoding="utf-8").read()
    n = len(text)
    print(f"字符 {n:,}")
    print(f"CJK {len(CJK.findall(text)):,}  假名 {len(KANA.findall(text)):,}  "
          f"西里尔 {len(CYR.findall(text)):,}  拉丁 {len(LATIN.findall(text)):,}")
    for pat in ("市镇", "{{", "}}", "[[", "]]", "|", "==", "<ref"):
        print(f"{pat!r}: {text.count(pat):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())