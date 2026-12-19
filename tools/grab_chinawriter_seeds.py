# 从中国作家网栏目页抓文章链接当爬虫种子（该站文章链接是单引号 href）。
import re
import sys
import urllib.request

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        raw = r.read()
    for enc in ("utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "ignore")


def article_links(html: str):
    out = []
    for m in re.finditer(r"href=['\"]([^'\"]*?/n1/\d{4}/[^'\"]+?\.html)['\"]", html):
        u = m.group(1)
        if u.startswith("/"):
            u = "http://www.chinawriter.com.cn" + u
        u = u.replace("https://www.chinawriter.com.cn", "http://www.chinawriter.com.cn")
        out.append(u)
    return out


def main() -> int:
    # 用法: grab_chinawriter_seeds.py out.txt base_url pages
    out_path, base, pages = sys.argv[1], sys.argv[2], int(sys.argv[3])
    seen, urls = set(), []
    if base.endswith(".html"):
        directory = base[: base.rfind("/") + 1]
    else:
        directory = base.rstrip("/") + "/"
    for i in range(0, pages):
        page = base if i == 0 else directory + f"index{i + 1}.html"
        try:
            html = fetch(page)
        except Exception as e:  # noqa: BLE001
            print(f"fail {page}: {e}")
            continue
        links = article_links(html)
        print(f"{page} -> {len(links)} links")
        for u in links:
            if u not in seen:
                seen.add(u)
                urls.append(u)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# chinawriter seeds\n")
        for u in urls:
            f.write(u + "\n")
    print(f"total {len(urls)} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())