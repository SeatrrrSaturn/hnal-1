# 过滤语料里的时政/国际新闻段落，避免模型满嘴国家名和领导人
import argparse
import re

KEYWORDS = [
    "美国", "日本", "韩国", "朝鲜", "俄罗斯", "乌克兰", "台湾", "白宫", "国会", "议会",
    "总统", "首相", "主席", "总书记", "共产党", "国民党", "政府", "外交部", "国防部",
    "联合国", "欧盟", "北约", "制裁", "关税", "选举", "政变", "军事", "军队", "战争",
    "导弹", "核武器", "领土", "主权", "外交", "意识形态", "政治局", "国务院",
    "特朗普", "拜登", "普京", "习近平", "安倍", "岸田", "马克龙", "朔尔茨",
]
PAT = re.compile("|".join(map(re.escape, KEYWORDS)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--max-chars", type=int, default=20_000_000)
    args = ap.parse_args()

    kept = 0
    dropped = 0
    out_chars = 0
    with open(args.src, encoding="utf-8") as f, open(args.out, "w", encoding="utf-8", newline="\n") as w:
        buf = []
        for line in f:
            line = line.rstrip("\n")
            if line:
                buf.append(line)
                continue
            if not buf:
                continue
            para = "\n".join(buf)
            buf.clear()
            if PAT.search(para) or len(para) < 20:
                dropped += 1
                continue
            w.write(para)
            w.write("\n\n")
            kept += 1
            out_chars += len(para)
            if out_chars >= args.max_chars:
                break
        if buf:
            para = "\n".join(buf)
            if not PAT.search(para) and len(para) >= 20 and out_chars < args.max_chars:
                w.write(para + "\n\n")
                kept += 1
                out_chars += len(para)
    print(f"保留 {kept} 段 / {out_chars} 字符，丢弃 {dropped} 段 -> {args.out}")


if __name__ == "__main__":
    main()