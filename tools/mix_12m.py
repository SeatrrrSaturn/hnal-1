# 12M 模型训练集：新爬文章 + 访谈 + 自传 + 百科 + 小说 + 问答，按字符数截断并去重
import argparse
import os
import re

ROOT = r"D:\work\zhiyu\data\corpus"
NAV_CATS = {"中国作家网", "全国代表大会", "服务", "会员", "文学奖项", "新闻", "访谈", "专题",
            "艺术", "理论评论", "文史", "科幻", "书汇", "新作品", "机构", "评论", "图片", "视频",
            "排行榜", "原创", "创作谈"}
POLITICAL = re.compile("|".join(map(re.escape, [
    "美国", "日本", "韩国", "朝鲜", "俄罗斯", "乌克兰", "台湾", "白宫", "国会", "议会",
    "总统", "首相", "主席", "总书记", "共产党", "国民党", "政府", "外交部", "国防部",
    "联合国", "欧盟", "北约", "制裁", "关税", "选举", "政变", "军事", "军队", "战争",
    "导弹", "核武器", "领土", "主权", "外交", "意识形态", "政治局", "国务院",
    "特朗普", "拜登", "普京", "习近平", "安倍", "岸田", "马克龙", "朔尔茨",
])))


def norm_title(t: str) -> str:
    t = t.strip()
    if t.startswith("访谈："):
        t = t[3:]
    if t.startswith("自传："):
        t = t[3:]
    t = t.split("--")[0]
    return re.sub(r"\s+", "", t)


def read_blocks(name: str):
    t = open(os.path.join(ROOT, name), encoding="utf-8", errors="ignore").read()
    return [b.strip("\n") for b in t.split("\n\n") if b.strip()]


def filter_blocks(blocks, seen, max_block=40000, min_block=400):
    kept = []
    for b in blocks:
        lines = [ln.strip() for ln in b.split("\n") if ln.strip()]
        if len(lines) < 2:
            continue
        title = lines[0]
        body = "\n".join(lines[1:])
        if len(b) < min_block or len(b) > max_block:
            continue
        parts = title.replace("访谈：", "", 1).split("--")
        if parts[0].strip() in NAV_CATS:
            continue
        hits = len(POLITICAL.findall(title + body))
        if hits > 10 or hits * 180 > len(body):
            continue
        nt = norm_title(title)
        if nt in seen:
            continue
        seen.add(nt)
        kept.append((title, body))
    return kept


def take(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text.strip()
    cut = text.rfind("\n", 0, limit)
    return text[: cut if cut > 0 else limit].strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "train_12m.txt"))
    ap.add_argument("--novel-chars", type=int, default=8_000_000)
    ap.add_argument("--wiki-chars", type=int, default=9_000_000)
    ap.add_argument("--instruct-chars", type=int, default=5_000_000)
    ap.add_argument("--interview2-chars", type=int, default=4_000_000)
    a = ap.parse_args()

    seen = set()
    parts = []

    new_blocks = filter_blocks(read_blocks("new_clean.txt"), seen)
    new_text = "\n\n".join(t + "\n" + b for t, b in new_blocks)
    parts.append(("新爬文章", new_text))

    ix_blocks = filter_blocks(read_blocks("interview_x2.txt"), seen)
    ix_text = "\n\n".join(t + "\n" + b for t, b in ix_blocks)
    parts.append(("访谈x2", ix_text))

    il2_blocks = filter_blocks(read_blocks("interview_lit2.txt")[1:], seen)  # 跳过首块栏目导航
    il2_text = take("\n\n".join(t + "\n" + b for t, b in il2_blocks), a.interview2_chars)
    parts.append(("访谈lit2", il2_text))

    autobio = take("\n\n".join(t + "\n" + b for t, b in filter_blocks(read_blocks("autobio.txt"), set())), 1_000_000)
    parts.append(("自传", autobio))

    for name, limit in [("wiki.txt", a.wiki_chars), ("novel.txt", a.novel_chars), ("instruct.txt", a.instruct_chars)]:
        t = open(os.path.join(ROOT, name), encoding="utf-8", errors="ignore").read()
        parts.append((name, take(t, limit)))

    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for _, text in parts:
            f.write(text)
            f.write("\n\n")
    total = 0
    for name, text in parts:
        print(f"{name}: {len(text):,} 字符")
        total += len(text)
    print(f"总计 {total:,} 字符 -> {a.out}")


if __name__ == "__main__":
    main()