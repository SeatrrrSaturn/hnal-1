# 清理新爬的中国作家网文章：去导航页、去重、按关键词密度滤掉时政内容
import glob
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


def keep(title: str, body: str) -> bool:
    if len(body) < 400:
        return False
    parts = title.split("--")
    if parts and parts[0].strip() in NAV_CATS:
        return False
    hits = len(POLITICAL.findall(title + body))
    if hits > 10 or hits * 180 > len(body):
        return False
    return True


def main() -> None:
    seen = set()
    kept_blocks = []
    dropped = 0
    for path in sorted(glob.glob(os.path.join(ROOT, "new_*.txt"))):
        name = os.path.basename(path)
        if name == "new_clean.txt":
            continue
        t = open(path, encoding="utf-8", errors="ignore").read()
        for block in t.split("\n\n"):
            block = block.strip("\n")
            if not block.strip():
                continue
            lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
            if len(lines) < 2:
                dropped += 1
                continue
            title = lines[0]
            body = "\n".join(lines[1:])
            if not keep(title, body):
                dropped += 1
                continue
            key = re.sub(r"\s+", "", title)[:36] + "|" + re.sub(r"\s+", "", body)[:60]
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            kept_blocks.append(title + "\n" + body)

    out = os.path.join(ROOT, "new_clean.txt")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(kept_blocks))
        f.write("\n\n")
    total = sum(len(b) for b in kept_blocks)
    print(f"保留 {len(kept_blocks)} 篇 / {total} 字符，丢弃 {dropped} 块 -> {out}")


if __name__ == "__main__":
    main()