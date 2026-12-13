"""数值题 pilot：A15 双路 vs 现状稠密，在留出公司的 105 道数值题上比 R@k。

四臂：
  A  稠密 top-60 → narrative CE          （我们目前的方案）
  B  双路（表路: 稠密+BM25+行标签 RRF top-15；文路: 稠密+BM25 top-15）→ unified CE
  C  同 B 但去掉行标签第三路（消融）
  D  稠密 top-60 → unified CE（隔离"路径"与"CE 模型"）

金标页：参考数字覆盖 ≥60% 判定的唯一页（数值题适用）。
"""
import collections
import json
import math
import re
import time

import numpy as np
import pyarrow.parquet as pq

NUMQ = re.compile(r"\d[\d,]*(?:\.\d+)?")
NUMR = re.compile(r"-?\d[\d,]*\.?\d+")
WORD = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")
STOP = set("""the and for with from that this were was are has have had its their which what when
where than then into over under about after before during while also more most such only other
""".split())
NEG = re.compile(r"exhibit\s+index|table\s+of\s+contents|^\s*signatures\s*$", re.I | re.M)
TOPK = 15


def norm_num(x):
    return x.replace(",", "")


def bm25_scores(query, docs, k1=1.2, b=0.75):
    """极简 BM25（只在候选报告页内跑）。"""
    q = [w for w in WORD.findall(query.lower()) if w not in STOP]
    if not q:
        return np.zeros(len(docs))
    toks = [[w for w in WORD.findall(d.lower()) if w not in STOP] for d in docs]
    N = len(docs)
    avgdl = sum(len(t) for t in toks) / max(N, 1) or 1
    df = collections.Counter()
    for t in toks:
        df.update(set(t))
    out = np.zeros(N)
    for i, t in enumerate(toks):
        tf = collections.Counter(t)
        dl = len(t) or 1
        s = 0.0
        for w in q:
            if w not in tf:
                continue
            idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * dl / avgdl))
        out[i] = s
    return out


def rrf(rank_lists, weights=None):
    sc = collections.defaultdict(float)
    for r, (lst, w) in enumerate(zip(rank_lists, weights or [1.0] * len(rank_lists))):
        for i, p in enumerate(lst):
            sc[p] += w / (60 + i)
    return sc


def main():
    import entity as E
    import search as S
    import torch
    from eval_rerank import ce_scores, load_ce

    rows = pq.ParquetFile("finder.parquet").read().to_pylist()
    hold = set(json.load(open("label_report.json", encoding="utf-8"))["holdout_tickers"])
    ents = E.Entity()
    num = []
    for r in rows:
        if (r.get("type") or "None") == "None":
            continue
        hit, _ = ents.find(r["text"])
        if hit & hold:
            num.append(r)
    print(f"留出公司的数值题 {len(num)}", flush=True)

    d = S.load()
    S.encoder()
    meta, pages, V = d["meta"], d["pages"], d["vecs"]
    pnums = [set(norm_num(x) for x in s) for s in
             __import__("pickle").loads(open("page_nums.pkl", "rb").read())]
    rowlab = {}
    for line in open("rowlabels.jsonl", encoding="utf-8"):
        r = json.loads(line)
        rowlab[f'{r["doc_id"]}'] = r["labels"]

    tick = {}
    for i, m in enumerate(meta):
        tick.setdefault(m["ticker"], []).append(i)
    tick = {t: np.array(v, dtype=np.int32) for t, v in tick.items()}
    bad = np.array([bool(NEG.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                    for p in pages])
    has_tbl = np.array([p["n_tables"] > 0 for p in pages])

    ces = {"narr": load_ce("./ce_narrative", "D:/RAG/table_qa/models/qwen3_reranker_base"),
           "unif": load_ce("D:/RAG/table_qa/models/qwen3_reranker_unified", None)}
    print("[CE] both loaded", flush=True)

    hits = {k: {1: 0, 3: 0, 5: 0} for k in ("A", "B", "C", "D")}
    n_gold, t0 = 0, time.time()

    for k, r in enumerate(num, 1):
        want = set()
        for x in r["references"]:
            want |= set(norm_num(y) for y in NUMR.findall(x if isinstance(x, str) else x.get("text", "")))
        if not want:
            continue
        q = r["text"]
        qv = S.embed([q])[0]
        sc = V.astype(np.float32) @ qv
        hit, _ = ents.find(q)
        hit = [t for t in hit if t in tick]
        if hit:
            sc[np.concatenate([tick[t] for t in hit])] += 0.15
        sc[bad] -= 0.10

        # 金标：数值覆盖 ≥60% 的唯一页
        order = np.argsort(-sc)[:300]
        cov = [(int(i), len(want & pnums[int(i)]) / len(want)) for i in order]
        top = [i for i, c in cov if c >= 0.6]
        if len(top) != 1:
            # 退一步：全库找覆盖最高且唯一的页
            best = max((c for _, c in cov), default=0)
            cands = [i for i, c in cov if c == best and c >= 0.6]
            if len(cands) != 1:
                continue
            gold = cands[0]
        else:
            gold = top[0]
        n_gold += 1

        def build(src_scores, mask=None):
            idx = np.arange(len(pages)) if mask is None else np.where(mask)[0]
            sub = src_scores[idx]
            return [int(idx[j]) for j in np.argsort(-sub)]

        cand = [int(i) for i in np.argsort(-sc)[:60]]
        texts = [pages[i]["text"] for i in cand]

        def run_ce(name, cand_list):
            cs = ce_scores(torch, *ces[name], q, [pages[i]["text"] for i in cand_list])
            cs = {cand_list[i]: v for i, v in cs.items()}
            coarse = {p: r for r, p in enumerate(cand_list)}
            ce_rank = {p: r for r, (p, _) in enumerate(sorted(cs.items(), key=lambda x: -x[1]))}
            fused = {p: 0.5 / (60 + coarse[p]) + 0.5 / (60 + ce_rank[p]) for p in cs}
            return [p for p, _ in sorted(fused.items(), key=lambda x: -x[1])]

        # 报告域（实体命中时）
        if hit:
            pl = [int(i) for t in hit for i in tick[t]]
        else:
            pl = [int(i) for i in np.argsort(-sc)[:200]]
        ptxt = [pages[i]["text"] for i in pl]
        base_rank = [pl[j] for j in np.argsort(-sc[pl])]
        b = bm25_scores(q, ptxt)
        b_rank = [pl[j] for j in np.argsort(-b)]
        mask = np.array([has_tbl[i] for i in pl])
        t_dense = [pl[j] for j in np.argsort(-np.where(mask, sc[pl], -1e9))]
        t_bm25 = [pl[j] for j in np.argsort(-np.where(mask, b, -1e9))]
        qts = set(w for w in WORD.findall(q.lower()) if w not in STOP and len(w) > 2)
        rowlex = []
        for i in pl:
            labs = rowlab.get(meta[i]["doc_id"], [])
            best = 0.0
            for lab in labs:
                lt = set(w for w in WORD.findall(lab.lower()) if w not in STOP)
                if lt and qts:
                    best = max(best, len(lt & qts) / len(qts))
            if best > 0:
                rowlex.append((i, best))
        rowlex.sort(key=lambda x: -x[1])
        row_rank = [i for i, _ in rowlex]

        ts = rrf([t_dense[:TOPK], t_bm25[:TOPK], row_rank[:TOPK]])
        table_path = [p for p, _ in sorted(ts.items(), key=lambda x: -x[1])][:TOPK]
        xs = rrf([base_rank[:TOPK], b_rank[:TOPK]])
        text_path = [p for p, _ in sorted(xs.items(), key=lambda x: -x[1])][:TOPK]
        merged = sorted(set(table_path) | set(text_path),
                        key=lambda p: -(ts.get(p, 0) + xs.get(p, 0)))
        ts_norow = rrf([t_dense[:TOPK], t_bm25[:TOPK]])
        table_path_nr = [p for p, _ in sorted(ts_norow.items(), key=lambda x: -x[1])][:TOPK]
        merged_nr = sorted(set(table_path_nr) | set(text_path),
                           key=lambda p: -(ts_norow.get(p, 0) + xs.get(p, 0)))

        arms = {
            "A": run_ce("narr", cand),
            "B": run_ce("unif", merged),
            "C": run_ce("unif", merged_nr),
            "D": run_ce("unif", cand),
        }
        for name, order_ in arms.items():
            for K in (1, 3, 5):
                if gold in order_[:K]:
                    hits[name][K] += 1
        if k % 15 == 0:
            el = time.time() - t0
            print(f"  {k}/{len(num)}｜金标 {n_gold}｜{el/k:.1f}s/题"
                  f"｜eta {(len(num)-k)*el/k/60:.0f} min", flush=True)

    print(f"\n有金标页 {n_gold} 题")
    print(f"{'臂':4s}{'配置':44s}{'R@1':>8s}{'R@3':>8s}{'R@5':>8s}")
    cfg = {"A": "稠密60 + narrative CE", "B": "A15双路(含行标签) + unified CE",
           "C": "A15双路(无行标签) + unified CE", "D": "稠密60 + unified CE"}
    for name in ("A", "B", "C", "D"):
        print(f"{name:4s}{cfg[name]:44s}" + "".join(f"{100*hits[name][K]/n_gold:7.1f}%" for K in (1, 3, 5)))
    json.dump({"n": n_gold, "hits": hits, "cfg": cfg},
              open("pilot_numeric.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
