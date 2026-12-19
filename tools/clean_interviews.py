# 把抓下来的网页正文筛成访谈语料：留标题/正文里有访谈特征的段落
import argparse
import re
import sys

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
TITLE_HINT = re.compile("访谈|对话|专访|对谈|采访|问答|口述|自述|讲述|聊天|面对面|星态度")
QA_HINT = re.compile(r"(记者|主持人|问|答|网易娱乐|澎湃新闻|新京报|南方周末|界面|人物)\s*[:：]")


def keep(title: str, body: str) -> bool:
    if len(body) < 800:
        return False
    # 时政词密度过高才丢，整篇偶尔提一次国家名不算
    hits = len(POLITICAL.findall(title + body))
    if hits > 10 or hits * 200 > len(body):
        return False
    hints = len(QA_HINT.findall(body))
    return bool(TITLE_HINT.search(title)) or hints >= 6


def main() -> int:
    ap = argparse.ArgumentParser()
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
                # 标题行常重复一次，去掉
                start = 1
                if lines[1] == title:
                    start = 2
                body = "\n".join(lines[start:])
                if not keep(title, body):
                    continue
                key = title[:40] + body[:40]
                if key in seen:
                    continue
                seen.add(key)
                w.write("访谈：" + title + "\n")
                w.write(body + "\n\n")
                kept += 1
                chars += len(body)
    print(f"保留 {kept} 篇 / {chars} 字符 -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())