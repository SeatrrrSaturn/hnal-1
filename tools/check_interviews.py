import re
import sys

POL = re.compile("美国|日本|政府|主席|总统|战争|军事|外交|共产党|国民党|台湾|俄罗斯|乌克兰")
TITLE = re.compile("访谈|对话|专访|对谈|采访|问答|口述|自述|讲述|聊天|面对面|星态度")
QA = re.compile(r"(记者|主持人|问|答|网易娱乐|澎湃新闻)\s*[:：]")

path = sys.argv[1]
text = open(path, encoding="utf-8", errors="replace").read()
blocks = text.split("\n\n")
n = len(blocks)
long = sum(1 for b in blocks if len(b) > 800)
title = sum(1 for b in blocks if TITLE.search(b.split("\n")[0]))
qa = sum(1 for b in blocks if len(QA.findall(b)) >= 3)
pol = sum(1 for b in blocks if POL.search(b))
print(f"块 {n}, >800字 {long}, 标题命中 {title}, QA>=3 {qa}, 政治命中 {pol}")
for b in blocks[:3]:
    print("样例:", b.split("\n")[0][:60], len(b))