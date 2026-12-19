# hnal-1

纯 C++20 手写的中文命令行语言模型。没有 PyTorch、没有 ggml、没有第三方推理框架：Transformer 的前向与反向传播、AdamW、LayerNorm、注意力、采样、分词、检索排序、输出自检全部在本仓库里实现，外部依赖只有 WinHTTP（联网检索）和 OpenMP（多线程）。

仓库目录是 `D:\work\zhiyu`，可执行文件是 `build/hnal-1.exe`。

## 发布

- GitHub：https://github.com/SeatrrrSaturn/hnal-1
- v1.0 权重（6.53M 参数）：https://github.com/SeatrrrSaturn/hnal-1/releases/download/v1.0/base_6m.bin
  下载后放到 `models/base.bin` 即可对话。
- 6.53M 配置：`d_model 256 / 7 层 / 8 头 / d_ff 896 / ctx 128`，32000 步 × batch 8，lr 1e-3、warmup 400，验证 loss 3.5781。

## 两条线

训练在离线阶段完成，产出并冻结一份权重：

1. 词表：出厂时固定，5593 个 token，训练和推理共用同一张表，只负责文字与编号互转。
2. 语料：从维基百科中文分片清洗出纯文本，脚本在 `tools/prepare_corpus.py`。
3. 分词：最长匹配切 token，再映射成 id。
4. 训练：每个位置遮住下一个词做交叉熵，反向传播改权重，AdamW + 余弦退火 + 梯度裁剪。
5. 冻结：训练结束写 `models/base.bin`，之后不再改动。

推理只做前向计算，不回写权重：

接收输入（含历史、系统设定）→ 文本清洗 → 切 token → 判断是否需要检索 → 拼入检索材料 → 前向 → 对全词表 softmax → 采样（贪心 / 温度 / top-k / top-p / 重复惩罚）→ 逐词续生成 → 还原文字 → 自检润色 → 输出并把本轮并入历史。

检索材料和多轮历史都只是临时上下文，不进入权重；换新会话历史清空。

## 目录

```
src/            全部源码（无第三方库）
  util.h        字符串、UTF-8、随机数、计时、文件
  vocab.*       固定词表、最长匹配分词、字节兜底
  model.*       Transformer 前向 / 反向 / AdamW / 存盘
  trainer.*     语料加载、采样训练、学习率调度、日志
  sampler.h     贪心 / 温度 / top-k / top-p / 重复惩罚
  retrieval.*   本地 BM25 + HTTP 检索接口
  selfcheck.*   安全检查、去重、截断、跑题指标
  chat.*        对话模板、历史管理、生成循环
  crawl.*       网页抓取（双队列、正文提取、GBK 转码）
  main.cpp      CLI
tools/
  prepare_corpus.py   parquet → 清洗后的语料 / 问答题对 / 检索资料 / 建表样本
  build_wordlist.py   jieba 切词 → 候选词表（繁转简）
  audit_vocab.py      词表体检（非汉字、假名、繁体、模板碎片）
vocab/          vocab.txt（冻结词表）、words.txt（jieba 候选词）
data/
  raw/          原始 parquet
  corpus/       wiki.txt、instruct.txt、vocab_sample.txt
  docs/         60 篇本地检索资料
models/         base.bin、训练日志
build/          hnal-1.exe 与运行时 DLL
```

## 编译

```
pwsh -File build.ps1
```

脚本按顺序找编译器：Windhawk 自带 clang（`C:\Program Files\Windhawk\Compiler\bin\clang++.exe`，需要 `--target=x86_64-w64-windows-gnu`）→ LLVM clang → g++。要求 C++20、OpenMP、AVX2；clang 分支会把 `libomp.dll` 复制到 `build/`。

也可以手写：

```
clang++ --target=x86_64-w64-windows-gnu -std=c++20 -O3 -mavx2 -mfma -fopenmp -DNDEBUG ^
  -Isrc src/*.cpp -o build/hnal-1.exe -lwinhttp -static-libgcc -static-libstdc++
```

## 词表

5593 个 token：10 个特殊符（PAD/UNK/BOS/EOS/系统/用户/助手/资料起止/空格）+ 256 个字节兜底 + 3127 个单字 + 2200 个词。

- 单字只收汉字、中文标点和全角标点，拉丁字母、数字、假名、西里尔字母、`{ } [ ] | = < >` 这类结构符号一律不进表。
- 词用 jieba 对语料切分后按频次取 2–4 字词，先做繁转简，避免「国/國」占两份。
- 未收录的生僻字走字节 token，所以 `encode → decode` 对任意 UTF-8 都无损。
- 词表 hash 写进模型文件，加载时校验，换词表旧模型会直接拒绝加载。

重建词表：

```
python tools/build_wordlist.py data/corpus/vocab_sample.txt vocab/words.txt 2200
build/hnal-1.exe vocab build --corpus data/corpus/vocab_sample.txt --words-file vocab/words.txt --out vocab/vocab.txt --chars 3200 --words 2200
python tools/audit_vocab.py vocab/vocab.txt 3127
```

## 训练

```
build/hnal-1.exe train --vocab vocab/vocab.txt ^
  --data data/corpus/wiki.txt,data/corpus/instruct.txt ^
  --steps 10000 --batch 8 --seq 128 ^
  --d-model 96 --layers 4 --heads 4 --d-ff 384 ^
  --lr 0.002 --warmup 200 --threads 4 ^
  --log-every 100 --save-every 500 --out models/base.bin
```

- 1.0M 示例：4 层、d_model 96、4 头、FFN 384、上下文 128。
- 6.53M（v1.0 权重）：`--d-model 256 --layers 7 --heads 8 --d-ff 896 --steps 32000 --batch 8 --lr 0.001 --warmup 400`，约 6.7 小时，验证 loss 3.5781。
- 12.18M（10000 步）：`--d-model 352 --layers 9 --heads 8 --d-ff 896 --steps 10000 --batch 16 --lr 0.0008 --warmup 250`，验证 loss 3.4646。
- 损失：下一个 token 的交叉熵；优化器 AdamW，权重衰减 0.01，梯度裁剪 1.0，学习率 warmup 后余弦退火到 10%。
- 日志：`models/train_v2.log`（人读）+ `models/train_log.csv`（step/loss/lr/tok/s）。
- 断点续训：`--resume models/base.bin`。
- 实测速度（i5-8365U，4 线程）：12M 级别约 700–850 tok/s。

## 推理

直接运行 `build/hnal-1.exe` 就进入对话；也可以把参数直接跟在后面，例如 `build/hnal-1.exe --temp 0.5`。推理默认 4 线程（这个模型规模下比 8 线程快约 3 倍），可用 `--threads` 改。

```
build/hnal-1.exe chat --vocab vocab/vocab.txt --model models/base.bin
build/hnal-1.exe ask  --vocab vocab/vocab.txt --model models/base.bin "什么是光合作用"
build/hnal-1.exe tokenize --vocab vocab/vocab.txt "人工智能是计算机科学的一个分支。"
build/hnal-1.exe info --vocab vocab/vocab.txt --model models/base.bin
build/hnal-1.exe eval --data data/corpus/wiki.txt --max-tokens 200000
build/hnal-1.exe gradcheck
```

`chat` 支持 `/help`、`/reset`、`/temp 0.5`、`/top-k 40`、`/top-p 0.9`、`/rep 1.15`、`/greedy on|off`、`/search on|off`、`/debug`、`/stats`、`/exit`。默认采样：温度 0.8、top-k 40、top-p 0.9、重复惩罚 1.15（窗口 64）。

`ask` 不带问题时从标准输入读，可以管道：`echo 什么是光合作用 | hnal-1 ask`。`ask` / `chat` 的默认模型和词表会先按当前目录找，找不到再按 exe 所在目录找，所以在任何目录调用都不用写绝对路径。每个子命令都可以 `hnal-1 help <命令>` 或 `hnal-1 <命令> --help` 查参数；写错参数会直接报错，不会静默用默认值。

## 联网爬虫（把网页文章喂给训练）

训练语料除了维基分片，还可以直接从网页抓正文：

```
build/hnal-1.exe crawl --urls tools/seeds.txt --out data/corpus/web.txt ^
  --max-pages 300 --depth 2 --max-chars 2000000 --delay 150
```

- 种子可以给文件（一行一个 URL）或逗号分隔的 URL，也可以直接写在命令后面。
- `--depth 2` 会跟着页面里的同站链接往下走两层；`--all-domains` 关掉同站限制。
- 两条队列：像正文的链接（`.html/.shtml` 且路径够长）进 `article_q` 优先抓，导航链接进 `other_q` 兜底，避免首页栏目页把配额吃光。
- 正文提取：干掉 script/style/head/nav/footer，块级标签转换行，实体解码，逐行要求至少 15 个汉字，整页至少 3 个长段落才算文章页；GBK/GB2312 页面自动转 UTF-8。
- 输出格式是 `标题\n正文\n\n`，可以直接拼进 `--data`：

```
build/hnal-1.exe train --data data/corpus/wiki.txt,data/corpus/instruct.txt,data/corpus/web.txt ...
```

抓完重跑 `tools/prepare_corpus.py`，它会把 `web.txt` 一并并进 `wiki.txt` 和建表样本。

## 检索

默认走本地 BM25：对 `data/docs` 里 60 篇资料做中文字符 unigram + bigram 索引，k1=1.5、b=0.75，对 gov.cn / edu.cn / wikipedia 来源加权，对日期新的加权，取前 3 段、最多 900 字拼进上下文。

需要接真实搜索时设两个环境变量：

```
set ZHIYU_SEARCH_ENDPOINT=https://your-search/api
set ZHIYU_SEARCH_KEY=...
```

请求体 `{"query": "...", "top_k": 3}`，期望返回：

```json
{"results": [{"title": "...", "url": "...", "snippet": "...", "date": "2026-01-01"}]}
```

## 自检

生成结束后依次过：安全词表（制作炸弹、制毒、儿童色情、自杀方法等命中即替换为拒答）、重复片段去除、重复标点压缩、句末标点补齐、超长截断；同时算问题关键词与答案的 CJK bigram 重合度作为跑题指标，低于阈值会在日志里提示。

## 语料

- 来源：`wikimedia/wikipedia` 的 `20231101.zh` 全部 6 个分片（CC BY-SA 4.0，共约 1.6GB parquet，`data/raw/`），外加 `hnal-1 crawl` 抓的网页正文。
- 清洗：去模板 `{{...}}`、表格 `{|...|}`、`<ref>`、HTML 标签、外链、`[[...]]` 只保留显示文字；截断「参考文献 / 外部链接 / 参见」之后的小节；繁转简；逐行过滤假名、西里尔字母、符号密度过高的行；丢弃「X 是法国 Y 省的一个市镇」这类模板条目。
- 产物：`wiki.txt` 40.8M 字符（3315 万汉字，5.9 万篇文章 + 590 段网页正文）、`instruct.txt` 6.0M 字符的问答题对、`vocab_sample.txt` 12M 字符、`docs/` 60 篇。
- 体检：假名 3 个、西里尔 5 个、结构符号约 1000 个（占比 0.002%）。

## 局限

- 6.53M 参数、128 上下文，能学会常见句式和搭配，但长文推理、事实准确性仍然有限。
- 语料是百科体加新闻，对话能力主要靠 `instruct.txt` 的问答题对，风格偏书面。
- 没有 KV cache，逐词生成时每步都重算整段前缀，长回答偏慢。
- 检索默认只有本地 60 篇资料，联网检索需要自己提供 endpoint。
- CPU 训练受功耗墙限制：4 核 8 线程实测 500–900 tok/s，想明显提升质量需要上 GPU 或更大模型。