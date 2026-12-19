# 3.75M 模型训练集：访谈 / 自传 / 百科 / 小说 / 问答，按字符数截断
import argparse


def take(path: str, limit: int) -> str:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        text = text[: cut if cut > 0 else limit]
    return text.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--instruct", required=True)
    ap.add_argument("--novel", required=True)
    ap.add_argument("--wiki", required=True)
    ap.add_argument("--interview", required=True)
    ap.add_argument("--autobio", required=True)
    ap.add_argument("--instruct-chars", type=int, default=4_000_000)
    ap.add_argument("--novel-chars", type=int, default=6_000_000)
    ap.add_argument("--wiki-chars", type=int, default=6_000_000)
    ap.add_argument("--interview-chars", type=int, default=3_500_000)
    ap.add_argument("--autobio-chars", type=int, default=160_000)
    ap.add_argument("--autobio-repeat", type=int, default=2)
    a = ap.parse_args()
    autobio = take(a.autobio, a.autobio_chars)
    parts = [
        ("访谈", take(a.interview, a.interview_chars)),
        ("自传", "\n\n".join([autobio] * a.autobio_repeat)),
        ("百科", take(a.wiki, a.wiki_chars)),
        ("小说", take(a.novel, a.novel_chars)),
        ("问答", take(a.instruct, a.instruct_chars)),
    ]
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for _, text in parts:
            f.write(text)
            f.write("\n\n")
    for name, text in parts:
        print(f"{name}: {len(text)} 字符")
    print(f"总计 -> {a.out}")


if __name__ == "__main__":
    main()