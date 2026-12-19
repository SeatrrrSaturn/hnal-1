# 按字符数截取三份语料拼成训练集，控制小说/问答/百科的配比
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
    ap.add_argument("--wiki", required=True)
    ap.add_argument("--novel", required=True)
    ap.add_argument("--instruct", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wiki-chars", type=int, default=18_000_000)
    ap.add_argument("--novel-chars", type=int, default=13_000_000)
    ap.add_argument("--instruct-chars", type=int, default=13_000_000)
    a = ap.parse_args()
    parts = [
        ("问答", take(a.instruct, a.instruct_chars)),
        ("小说", take(a.novel, a.novel_chars)),
        ("百科", take(a.wiki, a.wiki_chars)),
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