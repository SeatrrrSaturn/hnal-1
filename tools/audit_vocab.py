#!/usr/bin/env python3
"""词表体检：查非汉字、假名/西里尔/拉丁、繁体残留、模板碎片。

用法: python tools/audit_vocab.py vocab/vocab.txt [词区起始下标]
"""
import re
import sys

from opencc import OpenCC

CC = OpenCC("t2s")
CJK = re.compile(r"^[\u4e00-\u9fff]")
KANA = re.compile(r"[\u3040-\u30ff]")
CYR = re.compile(r"[\u0400-\u04ff]")
LATIN = re.compile(r"[A-Za-z]")
DIGIT = re.compile(r"[0-9]")
JUNK_WORDS = ("参考文", "参考文献", "外部链接", "参考资料", "utc", "insee",
              "市镇", "海峡省", "北部省", "法国北", "国北部", "开国少将",
              "政治委员", "军区", "司令员", "参谋长")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    tokens = [ln.rstrip("\n") for ln in open(sys.argv[1], encoding="utf-8")]
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    print(f"条目 {len(tokens)}，检查区间 [{start}, {len(tokens)})")

    bad_script = [t for t in tokens if KANA.search(t) or CYR.search(t) or LATIN.search(t) or DIGIT.search(t)]
    print(f"含假名/西里尔/拉丁/数字: {len(bad_script)} {bad_script[:10]}")

    bad_char = [t for t in tokens[start:] if len(t) == 1 and not CJK.match(t)]
    print(f"非汉字的单字条目: {len(bad_char)} {bad_char[:20]}")

    trad = [t for t in tokens[start:] if t and CC.convert(t) != t]
    print(f"繁体残留: {len(trad)} {trad[:20]}")

    junk = [t for t in tokens if any(j in t for j in JUNK_WORDS)]
    print(f"模板/地名碎片: {len(junk)} {junk[:20]}")

    words = tokens[start:]
    print(f"词区前 40: {' '.join(words[:40])}")
    print(f"词区后 40: {' '.join(words[-40:])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())