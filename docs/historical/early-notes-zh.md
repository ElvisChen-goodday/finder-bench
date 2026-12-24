> **SUPERSEDED（历史工作日志，禁止引用其中数字）**：数字与结论以英文 [README.md](../../README.md) 为准。
> 本文记录当时的逐节实验过程，部分条目（如旧判官重解轮次、早期检索口径）已被后续结果取代。

# finder_bench — FinDER 公开基准的页级检索库

**边界**：本目录只针对 [FinDER](https://huggingface.co/datasets/Linq-AI-Research/FinDER) 公开基准（AMC 2025 论文的检索/问答数据集）。
**不复用** `D:\RAG\data\finder\`（旧 FinDER 管线项目）的任何代码、索引或结论，只把同一批 EDGAR 原始 HTML 当输入数据。
FinLongDocQA 与 LEDGER 是另外两条线，与本目录无关。

---

## 1. 数据

| 项 | 值 |
|---|---|
| 10-K 原文 | 497 份 EDGAR HTML（2.0 GB）；官方 `10-k.zip` 142 MB 正在下载，到齐后可逐文件校验 |
| 题目 | `finder.parquet` 5,703 题（13 MB，官方 parquet，含 `text / references / answer / type / category`） |
| 参考资料 | 6,121 条 `references`，中位 1,804 字符、p95 8,642、max 32,767 |

## 2. 切分：A15 口径（保留表格二维结构）

论文只写了一句 "raw HTML documents are parsed to remove tags, then segmented into paragraphs"，未给实现。从 references 反推出三条证据：

1. 长度 5–32,767 字符、分布极不规律 → **不是固定长度切分**
2. 42.3% 含 `Consolidated / Statements of / In millions`，72.5% 含 ≥5 个数字 → **大量是整张表**
3. 对齐 CBOE 原文：一条 reference = 「公司名 / 报表名 / 期间 / 单位」四个 `<p>` + 紧随的 `<table>` → **单元 = 表标题 + 整张表**

本目录采用的规则（`html2pages.py`）：

| 规则 | 说明 |
|---|---|
| 表格 → GFM pipe 表 | 单元格内文本直接相连（`1,445` + `.1` → `1,445.1`），单元格间 `|` 分隔；**不句化、不拍平** |
| 删全空列 | EDGAR 用空 `<td>` 做布局留白，14 列→9 列，行才能按列读 |
| 超大表按行拆 | 超过 2×目标页长时按 `tr` 拆开并重复表头 |
| 剔 XBRL 隐藏块 | `display:none` / `ix:header` 里是 40 万字符的 XBRL 事实堆，不剔会污染召回（曾是 726 个 5×10⁵ 字符的"页"） |
| 页长 | 目标 3,600 字符（A15 页中位 3,823），**不切断表格** |

**产出**：77,082 页 / 251.5M 字符 / 45.8% 含表 / 可解析 GFM 表 54,413 张、590,226 数据行。
页字符 p10 2,605｜中位 3,318｜p90 3,579｜max 67,439。超 4,000 字符的页 3.9%（索引按 1024 token 截断，这部分会丢内容）。

## 3. 向量库：一页一个向量

```
页文本（GFM 表原样）→ BGE-M3（CLS，1024 维）→ L2 归一 → fp16
```

| 项 | 值 |
|---|---|
| 规模 | 77,082 × 1024 |
| 体积 | `vectors.npy` 158 MB |
| 编码 | 61 页/秒，20.9 分钟（5070Ti 16GB，batch 32，max_len 1024） |
| 元数据 | `meta.jsonl` 8 MB（doc_id / ticker / year / page / nchars / n_tables） |

文件：`pages.jsonl`（页文本）、`meta.jsonl`、`vectors.npy`、`build_index.log`。

## 4. 检索实测

```bash
python search.py "Delta in CBOE Data & Access Solutions rev from 2021-23." 3
```

```
[1] cos=0.606  DAL#p119    ← Delta 航空（"Delta" 歧义）
[2] cos=0.598  CBOE#p105   ← 正确页：收入分解表
[3] cos=0.596  WBD#p144
```

**内容体检**（`eval_content.py 100 5 0.6`，不做 id 对齐：看参考里的数字能否在 top-k 页找到，阈值 60% 覆盖）：

| 口径 | hit@1 | hit@3 | hit@5 |
|---|---|---|---|
| single（单页须覆盖 60% 参考数字） | 9.0% | 22.0% | **24.0%** |
| union（top-k 页合并覆盖 60%） | 9.0% | 23.0% | **28.0%** |
| 词面（参考长词 ≥70% 出现在某页） | — | — | 17.0% |

对照论文（id 级，10,000 题）：BM25 R@5 26.5 / ColBERT 37.0。
**两个口径不可直接比**：我们的阈值是"单页覆盖 60% 数字"，参考有 100+ 个数字时必须一页装下整张表。

## 4.1 实体软过滤 A/B（同一批 100 题）

**实体识别**（`entity.py`）：ticker（排除 62 个歧义 ticker）+ 注册名（XBRL `dei:EntityRegistrantName`，496/497）+ 忽略大小写的词边界匹配。
全库 5,703 题：**唯一命中 80.1%｜多命中 4.8%（比较题）｜无命中 15.1%**。

**打分**：`score = cos + bonus·[页属于目标报告] − 0.10·[页是 EXHIBITS/TOC/SIGNATURES/封面]`（负向页 2,181 个，2.8%）。

| 指标（参考数字覆盖 ≥60%） | A 纯稠密 | B 软过滤 | Δ |
|---|---|---|---|
| single@1 | 9.0% | 15.0% | **+6.0** |
| single@3 | 22.0% | 33.0% | **+11.0** |
| single@5 | 24.0% | 39.0% | **+15.0** |
| union@5 | 28.0% | 41.0% | **+13.0** |

配对：**改善 22 题 / 变差 5 题**（符号检验 p≈0.001）。

**bonus 扫描**（不敏感、无悬崖）：

| bonus | 0.04 | 0.08 | 0.15 | 0.25 |
|---|---|---|---|---|
| single@5 | 32.0% | 37.0% | **39.0%** | 39.0% |
| 变差题数 | 3 | 4 | 5 | 5 |

> 关键决定：**软过滤而非硬过滤**。15.1% 的题识别不出实体（所有格/别名/跨公司比较），硬过滤会把正解一起删掉；软过滤最坏退化成全局检索。



## 5. 已知问题

| 问题 | 证据 |
|---|---|
| **实体混淆** | "Delta in CBOE ..." 首位命中 Delta 航空；"weighted average shares outstanding" 首位命中 MKTX 而非 CBOE —— 这正是论文 Table 5 里查询改写 +8pp 的动机 |
| 页粒度 ≠ 参考粒度 | 参考中位 1,804 字符，页中位 3,318；一条参考可能落在 1–2 页 |
| 单向量池化 | 一页约 950 token 被压成一个点，数值细节被平均掉（与 LEDGER 同一结论） |
| 6,121 条参考 vs 77,082 页 | 没有 id 级金标，只有内容级体检 |

## 6. 下一步候选

1. CE 精排（读原文，不看池化向量）——LEDGER 上单组件收益最大（R@5 +8.7pp）
2. ticker/别名过滤（FinDER 题目常含公司名，先把搜索域缩到 1 份报告）
3. ColBERT token 级两段式——LEDGER 上 rel==2 R@5 42.42 全超论文
4. RAGAS 评生成（金标 references 当上下文，评 faithfulness / answer_correctness / context_* ）

## 7. 文件

```
html2pages.py     HTML → GFM 表保留 → 页（切分）
build_index.py    页 → BGE-M3 向量库
search.py         检索 / --eval 内容体检
eval_content.py   数字覆盖 / 词面覆盖 双口径体检
pages.jsonl       77,082 页
meta.jsonl        页元数据
vectors.npy       77,082×1024 fp16
finder.parquet    官方 5,703 题
build_pages3.log / build_index3.log  运行日志
```
