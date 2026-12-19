# 把抓下来的页面筛成自传/回忆录语料
import argparse
import re

POLITICAL = re.compile(
    "|".join(
        map(
            re.escape,
            [
                "美国", "日本", "韩国", "朝鲜", "俄罗斯", "乌克兰", "台湾", "白宫", "国会",
                "议会", "总统", "首相", "主席", "总书记", "共产党", "国民党", "政府",
                "外交部", "国防部", "联合国", "欧盟", "北约", "制裁", "关税", "选举",
                "政变", "军事", "军队", "战争", "导弹", "核武器", "领土", "主权", "外交",
                "意识形态", "政治局", "国务院",
            ],
        )
    )
)
TITLE_HINT = re.compile("自传|自述|回忆录|我的故事|从文|朝花夕拾|四十自述|我的前半生|口述|讲述|往事|回忆|童年|生平|自序")


def keep(title: str, body: str, any_title: bool = False) -> bool:
    if len(body) < 1200:
        return False
    hits = len(POLITICAL.findall(title + body))
    if hits > 12 or hits * 160 > len(body):
        return False
    return any_title or bool(TITLE_HINT.search(title))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trusted", action="store_true", help="输入全是手工挑过的种子页，标题不再按关键词筛")
    ap.add_argument("out")
    ap.add_argument("inputs", nargs="+")
    args = ap.parse_args()
    seen = set()
    kept = 0
    chars = 0
    with open(args.out, "w", encoding="utf-8", newline="\n") as w:
        for path in args.inputs:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
            for block in text.split("\n\n"):
                lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
                if len(lines) < 3:
                    continue
                title = lines[0]
                start = 1
                if lines[1] == title:
                    start = 2
                body = "\n".join(lines[start:])
                if not keep(title, body, args.trusted):
                    continue
                key = title[:40] + body[:40]
                if key in seen:
                    continue
                seen.add(key)
                w.write("自传：" + title + "\n")
                w.write(body + "\n\n")
                kept += 1
                chars += len(body)
    print(f"保留 {kept} 篇 / {chars} 字符 -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())