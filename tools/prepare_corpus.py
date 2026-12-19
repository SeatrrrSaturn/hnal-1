#!/usr/bin/env python3
"""把维基百科 parquet 分片清理成训练语料 + 本地检索资料 + 建表样本。

用法: python tools/prepare_corpus.py <parquet> <项目根目录>
产物:
  data/corpus/wiki.txt         纯文本语料（训练）
  data/corpus/instruct.txt     问答题对（训练对话格式）
  data/corpus/vocab_sample.txt 建词表用的频率样本
  data/docs/*.txt              本地检索资料（每篇一个文件）
"""
import glob
import os
import re
import sys

import pyarrow.parquet as pq
from opencc import OpenCC

CC = OpenCC("t2s")  # 维基是简繁混排，统一转简体，避免一个意思占两份词表

URL_RE = re.compile(r"https?://\S+")
REF_BLOCK_RE = re.compile(r"<ref[^>]*>.*?</ref>", re.S | re.I)
REF_SELF_RE = re.compile(r"<ref[^>]*/>", re.I)
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
TAG_RE = re.compile(r"<[^>]{1,120}>")
LINK_RE = re.compile(r"\[\[([^\]\|]+)(?:\|([^\]]*))?\]\]")
EDIT_RE = re.compile(r"[（(]\s*编辑\s*[)）]|\[\s*编辑\s*\]")
SPACE_RE = re.compile(r"[ \t\u00a0\u200b\u200e\u200f]+")
BLANK_RE = re.compile(r"\n{3,}")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
KANA_RE = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff]")
CYR_RE = re.compile(r"[\u0400-\u04ff]")
LATIN_RE = re.compile(r"[A-Za-z]")
# 括号里的外文原名（法语：Saint-Omer）、拉丁学名之类整段去掉
FOREIGN_PAREN_RE = re.compile(r"[（(][^（）()]{0,80}[A-Za-z\u0400-\u04ff\u3040-\u30ff][^（）()]{0,80}[)）]")
CJK_PUNCT = set("，。、；：？！“”‘’（）《》〈〉…—·「」『』【】～")
ENTITIES = {"&nbsp;": " ", "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"',
            "&#160;": " ", "&mdash;": "—", "&ndash;": "–", "&middot;": "·"}

# 这些小节之后基本都是引用列表、分类、脚注，整段截断
CUT_SECTIONS = {
    "参考文献", "参考文獻", "参考资料", "參考資料", "参考来源", "參考來源", "参考资料",
    "外部链接", "外部連結", "参见", "參見", "注释", "註釋", "脚注", "腳註",
    "延伸阅读", "延伸閱讀", "相关条目", "相關條目", "來源", "参考", "参考书目",
}
DROP_LINK_PREFIX = ("file:", "文件:", "image:", "图像:", "category:", "分類:", "分类:")


def strip_tables(text: str) -> str:
    while True:
        s = text.find("{|")
        if s < 0:
            return text
        e = text.find("|}", s)
        if e < 0:
            return text[:s]
        text = text[:s] + " " + text[e + 2:]


def strip_templates(text: str) -> str:
    while True:
        start = text.find("{{")
        if start < 0:
            return text
        depth, i = 0, start
        while i < len(text) - 1:
            if text.startswith("{{", i):
                depth += 1
                i += 2
            elif text.startswith("}}", i):
                depth -= 1
                i += 2
                if depth == 0:
                    break
            else:
                i += 1
        if depth == 0:
            text = text[:start] + " " + text[i:]
        else:  # 未闭合的模板，从开头截断
            return text[:start]


def fix_links(text: str) -> str:
    def repl(m: re.Match) -> str:
        target = m.group(1).strip()
        if target.lower().startswith(DROP_LINK_PREFIX):
            return " "
        return (m.group(2) or target).strip()

    return LINK_RE.sub(repl, text)


def symbol_ratio(line: str) -> float:
    bad = 0
    for ch in line:
        if ch in CJK_PUNCT or ch.isdigit():
            continue
        if CJK_RE.match(ch):
            continue
        if ch.isalpha():  # 拉丁字母，少量可以保留
            continue
        bad += 1
    return bad / max(1, len(line))


def clean(text: str) -> str:
    text = CC.convert(text)
    text = COMMENT_RE.sub(" ", text)
    text = REF_BLOCK_RE.sub(" ", text)
    text = REF_SELF_RE.sub(" ", text)
    text = strip_tables(text)
    text = strip_templates(text)
    text = fix_links(text)
    text = TAG_RE.sub(" ", text)
    text = FOREIGN_PAREN_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    for k, v in ENTITIES.items():
        text = text.replace(k, v)
    text = EDIT_RE.sub(" ", text)
    text = text.replace("\r", "\n")
    text = SPACE_RE.sub(" ", text)

    out = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith(("{|", "|}", "|-", "!")) or line.startswith("|"):
            continue
        if line.count("|") >= 2:
            continue
        line = line.lstrip("*#:; ").strip()
        if line.startswith("==") and line.endswith("=="):
            line = line.strip("= ").strip()
            if line in CUT_SECTIONS:
                break
        if line in CUT_SECTIONS:
            break
        if line.startswith(("Category:", "分类：")):
            break
        if len(line) < 2:
            continue
        if KANA_RE.search(line) or CYR_RE.search(line):
            continue
        cjk_n = len(CJK_RE.findall(line))
        if cjk_n < len(line) * 0.5:
            continue
        if len(LATIN_RE.findall(line)) > cjk_n * 0.3:
            continue
        if symbol_ratio(line) > 0.2:
            continue
        if not cjk_n:
            continue
        out.append(line)
    return "\n".join(out).strip()


def first_sentences(text: str, limit: int = 110) -> str:
    flat = text.replace("\n", " ")
    parts = re.split(r"(?<=[。！？])", flat)
    out = ""
    for p in parts:
        if len(out) + len(p) > limit:
            break
        out += p
    if not out:
        out = flat[:limit]
    return out.strip()


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    src, root = sys.argv[1], sys.argv[2]
    corpus_dir = os.path.join(root, "data", "corpus")
    docs_dir = os.path.join(root, "data", "docs")
    os.makedirs(corpus_dir, exist_ok=True)
    os.makedirs(docs_dir, exist_ok=True)

    if os.path.isdir(src):
        sources = sorted(glob.glob(os.path.join(src, "*.parquet")))
    else:
        sources = [p for p in src.split(",") if p]
    if not sources:
        print("没有 parquet 输入")
        return 1

    max_wiki = 40_000_000
    max_instr = 6_000_000
    max_sample = 12_000_000
    max_web = 6_000_000
    wiki_parts, instr_parts = [], []
    wiki_chars = instr_chars = 0
    docs_saved = 0
    seen_titles = set()
    articles = dropped = 0

    for path in sources:
        print(f"读取 {path}")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=256, columns=["title", "text"]):
            titles = batch.column(0).to_pylist()
            texts = batch.column(1).to_pylist()
            for title, text in zip(titles, texts):
                if not title or not text or title in seen_titles:
                    continue
                seen_titles.add(title)
                body = clean(text)
                if len(body) < 200:
                    dropped += 1
                    continue
                # 法国市镇模板条目：整篇都是“X是法国Y省的一个市镇”的填空，去掉避免模型只会背地理套话
                if body.count("市镇") >= 2:
                    dropped += 1
                    continue
                cjk = len(CJK_RE.findall(body))
                if cjk < len(body) * 0.5:
                    dropped += 1
                    continue
                articles += 1
                body = body[:2600]
                if wiki_chars < max_wiki:
                    part = f"{title}\n{body}\n\n"
                    wiki_parts.append(part)
                    wiki_chars += len(part)
                if instr_chars < max_instr:
                    summary = first_sentences(body)
                    if 20 <= len(summary) <= 160:
                        q = f"用户：{title}是什么？\n助手：{summary}\n\n" if articles % 2 else \
                            f"用户：介绍一下{title}。\n助手：{summary}\n\n"
                        instr_parts.append(q)
                        instr_chars += len(q)
                if docs_saved < 60 and len(body) > 400:
                    safe = re.sub(r"[\\/:*?\"<>|]", "_", title)[:60]
                    with open(os.path.join(docs_dir, f"{safe}.txt"), "w", encoding="utf-8") as f:
                        f.write(f"{title}\n{body}\n")
                    docs_saved += 1
            if wiki_chars >= max_wiki and instr_chars >= max_instr and docs_saved >= 60:
                break

    # 网页语料（zhiyu crawl 的产物）：已经是一段段纯文本，简单过一遍就行
    web_path = os.path.join(corpus_dir, "web.txt")
    web_chars = 0
    if os.path.exists(web_path):
        with open(web_path, encoding="utf-8") as f:
            blocks = f.read().split("\n\n")
        for block in blocks:
            block = block.strip()
            if len(block) < 200:
                continue
            if web_chars >= max_web:
                break
            wiki_parts.append(block + "\n\n")
            wiki_chars += len(block) + 2
            web_chars += len(block)

    wiki_text = "".join(wiki_parts)
    with open(os.path.join(corpus_dir, "wiki.txt"), "w", encoding="utf-8") as f:
        f.write(wiki_text)
    with open(os.path.join(corpus_dir, "instruct.txt"), "w", encoding="utf-8") as f:
        f.write("".join(instr_parts))

    # 建表样本：隔篇取样，避免只取到开头几篇
    sample, sample_chars, i = [], 0, 0
    while i < len(wiki_parts) and sample_chars < max_sample:
        sample.append(wiki_parts[i])
        sample_chars += len(wiki_parts[i])
        i += 2
    with open(os.path.join(corpus_dir, "vocab_sample.txt"), "w", encoding="utf-8") as f:
        f.write("".join(sample))

    junk = sum(wiki_text.count(p) for p in ("{{", "}}", "[[", "]]", "|", "<ref", "=="))
    print(f"文章 {articles} 篇，丢弃 {dropped} 篇，来源 {len(sources)} 个分片")
    print(f"wiki.txt {wiki_chars/1e6:.1f} M 字符（网页 {web_chars/1e6:.1f} M），残留结构符号 {junk}")
    print(f"instruct.txt {instr_chars/1e6:.1f} M 字符")
    print(f"vocab_sample.txt {sample_chars/1e6:.1f} M 字符")
    print(f"docs {docs_saved} 篇")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())