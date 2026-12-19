# 把 GBK/UTF-8 小说文本清洗成 UTF-8 语料，一篇文件之间用空行隔开
import argparse
import os
import re
import sys

AD_PAT = re.compile(
    r"(https?://|www\.|请记住|请收藏|最新章节|首发|笔趣阁|顶点小说|无弹窗|全文阅读|手机阅读|"
    r"加入书签|投推荐票|求月票|作者的话|PS[:：]|ps[:：])",
    re.I,
)
CTRL_PAT = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u200b-\u200f\ufeff]")


def decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            text = data.decode(enc)
            bad = text.count("\ufffd")
            if bad <= max(3, len(text) // 2000):
                return text
        except UnicodeDecodeError:
            continue
    return data.decode("gb18030", errors="replace")


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CTRL_PAT.sub("", text)
    out = []
    blank = 0
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            blank += 1
            if blank <= 1 and out:
                out.append("")
            continue
        blank = 0
        if AD_PAT.search(line):
            continue
        # 纯符号/分隔线丢掉
        if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", line):
            continue
        out.append(line)
    return "\n".join(out).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    args = ap.parse_args()

    files = []
    for name in sorted(os.listdir(args.src)):
        if name.lower().endswith(".txt"):
            files.append(os.path.join(args.src, name))
    if not files:
        print("没有 txt 文件", file=sys.stderr)
        return 1

    total_chars = 0
    books = 0
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for path in files:
            with open(path, "rb") as fh:
                raw = fh.read()
            text = clean(decode(raw))
            if len(text) < 1000:
                print(f"跳过太短: {os.path.basename(path)}")
                continue
            f.write(text)
            f.write("\n\n")
            books += 1
            total_chars += len(text)
            print(f"{os.path.basename(path)}  {len(text)} 字符")
    print(f"完成: {books} 本, {total_chars} 字符 -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())