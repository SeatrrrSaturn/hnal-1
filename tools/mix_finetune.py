# 按字符数截取小说和问答，拼成一份配比固定的续训语料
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
    ap.add_argument("novel")
    ap.add_argument("instruct")
    ap.add_argument("out")
    ap.add_argument("--novel-chars", type=int, default=9_000_000)
    ap.add_argument("--instruct-chars", type=int, default=3_000_000)
    a = ap.parse_args()
    novel = take(a.novel, a.novel_chars)
    instruct = take(a.instruct, a.instruct_chars)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(instruct)
        f.write("\n\n")
        f.write(novel)
        f.write("\n")
    print(f"小说 {len(novel)} 字符，问答 {len(instruct)} 字符 -> {a.out}")


if __name__ == "__main__":
    main()