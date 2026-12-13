"""A15 原版管线（逐行对齐）在 FinDER 数值题上的实测。

与 A15 build_two_path_cands.py + agent_local.CERetriever 完全一致：
  · TRE=[a-z0-9]+ ｜ STOP/FRAME/GENERIC 原表 ｜ norm_query 去问句框架
  · BM25: k1=2.5, b=0.75, GENERIC 与年份权重 0.25
  · 表格路：含表页 mask 内 (稠密+BM25) RRF + 行标签词面第三路 → top-30
  · 正文路：全页 (稠密+BM25) RRF → top-30；并集 → CE(unified, α=0.5, 两段取 max) → top-5

对照臂 O：我们现状（稠密 top-60 → narrative CE）
"""
import collections
import json
import math
import re
import time

import numpy as np
import pyarrow.parquet as pq

TRE = re.compile(r"[a-z0-9]+")
STOP = set("the a an of and or in on for to by with from as at is are were was be been which what "
           "how much many does did do company year".split())
FRAME = [r"^what (percentage|percent|ratio|fraction) of ", r"^what (was|is|were|are) the ",
         r"^what (was|is|were|are) ", r"^how much (was|were|did|does) ", r"^how many ",
         r"^what ", r"^calculate the ", r"^compute the ", r"^by what percentage "]
GENERIC = set("""total totals revenue revenues net sales sale change changes percentage percent
amount amounts value values increase decrease increased decreased year years period end december
january february march april may june july august september october november 31 30 1 2 3 4 5 6
other including consolidated combined average per share reported fiscal""".split())
TOPK = 30
NUMR = re.compile(r"-?\d[\d,]*\.?\d+")


def norm_query(q):
    s = q.lower().strip().rstrip("?. ")
    changed = True
    while changed:
        changed = False
        for pat in FRAME:
            s2 = re.sub(pat, "", s)
            if s2 != s:
                s, changed = s2, True
    return s.strip()


def bm25(query, texts, pl):
    qt = [t for t in TRE.findall(query.lower()) if t not in STOP and len(t) > 1]
    docs = [[t for t in TRE.findall(texts[p].lower()) if t not in STOP and len(t) > 1] for p in pl]
    N = len(docs)
    avg = sum(len(x) for x in docs) / max(N, 1) or 1
    df = collections.Counter()
    for x in docs:
        for t in set(x):
            df[t] += 1
    out = np.zeros(N, dtype=np.float32)
    for i, doc in enumerate(docs):
        tf = collections.Counter(doc)
        for t in qt:
            if t not in tf:
                continue
            w = 0.25 if (t in GENERIC or re.fullmatch(r"(19|20)\d\d", t)) else 1.0
            idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
            f = tf[t]
            out[i] += w * idf * f * 2.5 / (f + 1.5 * (1 - 0.75 + 0.75 * len(doc) / avg))
    return out


def main():
    import entity as E
    import search as S
    import torch
    from eval_rerank import ce_scores, load_ce

    rows = pq.ParquetFile("finder.parquet").read().to_pylist()
    hold = set(json.load(open("label_report.json", encoding="utf-8"))["holdout_tickers"])
    ents = E.Entity()
    num = [r for r in rows if (r.get("type") or "None") != "None"
           and (ents.find(r["text"])[0] & hold)]
    print(f"数值题 {len(num)}", flush=True)

    d = S.load()
    S.encoder()
    meta, pages, V = d["meta"], d["pages"], d["vecs"]
    pnums = [set(x.replace(",", "") for x in s) for s in
             __import__("pickle").loads(open("page_nums.pkl", "rb").read())]
    rowlab = {}
    for line in open("rowlabels.jsonl", encoding="utf-8"):
        r = json.loads(line)
        rowlab[r["doc_id"]] = r["labels"]
    tick = {}
    for i, m in enumerate(meta):
        tick.setdefault(m["ticker"], []).append(i)
    tick = {t: np.array(v, dtype=np.int32) for t, v in tick.items()}
    has_tbl = np.array([p["n_tables"] > 0 for p in pages])
    NEGP = re.compile(r"exhibit\s+index|table\s+of\s+contents|^\s*signatures\s*$", re.I | re.M)
    bad = np.array([bool(NEGP.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                    for p in pages])

    ce_a15 = load_ce("D:/RAG/table_qa/models/qwen3_reranker_unified", None)
    ce_our = load_ce("./ce_narrative", "D:/RAG/table_qa/models/qwen3_reranker_base")
    print("[CE] loaded", flush=True)

    hits = {"A15": {1: 0, 3: 0, 5: 0}, "O": {1: 0, 3: 0, 5: 0}}
    pair = {5: [0, 0]}
    n_gold, t0 = 0, time.time()
    sizes = []

    for k, r in enumerate(num, 1):
        want = set()
        for x in r["references"]:
            want |= set(y.replace(",", "") for y in NUMR.findall(
                x if isinstance(x, str) else x.get("text", "")))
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

        cands = [int(i) for i in np.argsort(-sc)[:300]]
        cov = {i: len(want & pnums[i]) / len(want) for i in cands}
        best = max(cov.values())
        gs = [i for i, c in cov.items() if c == best and c >= 0.6]
        if len(gs) != 1:
            continue
        gold = gs[0]
        n_gold += 1

        # ── A15 原版 ──
        pl = [int(i) for t in hit for i in tick[t]] or [int(i) for i in np.argsort(-sc)[:200]]
        ptxt = [None] * len(pages)
        pmap = {}
        for p in pl:
            pmap[p] = pages[p]["text"]
        b = bm25(norm_query(q), {p: pages[p]["text"] for p in pl}, pl)
        mask = np.array([has_tbl[p] for p in pl])
        s_sub = sc[pl]
        qts = set(t for t in TRE.findall(norm_query(q)) if t not in STOP and len(t) > 1)
        rowlex = {}
        for p in pl:
            best_r = 0.0
            for lab in rowlab.get(meta[p]["doc_id"], []):
                lt = set(TRE.findall(lab.lower()))
                if lt and qts:
                    best_r = max(best_r, len(lt & qts) / len(qts))
            rowlex[p] = best_r
        tscore = collections.defaultdict(float)
        for arr in (s_sub, b):
            order = np.argsort(-np.where(mask, arr, -1e9))
            for rr, j in enumerate(order):
                tscore[pl[j]] += 1.0 / (60 + rr)
        for rr, p in enumerate(sorted(rowlex, key=lambda x: -rowlex[x])):
            tscore[p] += 1.0 / (60 + rr)
        table_path = [p for p, _ in sorted(tscore.items(), key=lambda x: -x[1])][:TOPK]
        xscore = collections.defaultdict(float)
        for arr in (s_sub, b):
            order = np.argsort(-arr)
            for rr, j in enumerate(order):
                xscore[pl[j]] += 1.0 / (60 + rr)
        text_path = [p for p, _ in sorted(xscore.items(), key=lambda x: -x[1])][:TOPK]
        merged = sorted(set(table_path) | set(text_path),
                        key=lambda p: -(tscore.get(p, 0) + xscore.get(p, 0)))
        sizes.append(len(merged))

        def ce_rank(model, cand):
            cs = ce_scores(torch, *model, q, [pages[i]["text"] for i in cand])
            cs = {cand[i]: v for i, v in cs.items()}
            coarse = {p: rr for rr, p in enumerate(cand)}
            cr = {p: rr for rr, (p, _) in enumerate(sorted(cs.items(), key=lambda x: -x[1]))}
            fused = {p: 0.5 / (60 + coarse[p]) + 0.5 / (60 + cr[p]) for p in cs}
            return [p for p, _ in sorted(fused.items(), key=lambda x: -x[1])]

        o_a15 = ce_rank(ce_a15, merged)
        dense60 = [int(i) for i in np.argsort(-sc)[:60]]
        o_our = ce_rank(ce_our, dense60)

        for name, order in (("A15", o_a15), ("O", o_our)):
            for K in (1, 3, 5):
                if gold in order[:K]:
                    hits[name][K] += 1
        if gold in o_a15[:5] and gold not in o_our[:5]:
            pair[5][0] += 1
        if gold in o_our[:5] and gold not in o_a15[:5]:
            pair[5][1] += 1
        if k % 15 == 0:
            el = time.time() - t0
            print(f"  {k}/{len(num)}｜金标 {n_gold}｜{el/k:.1f}s/题"
                  f"｜eta {(len(num)-k)*el/k/60:.0f} min", flush=True)

    print(f"\n有金标页 {n_gold} 题｜A15 并集候选中位 {int(np.median(sizes)) if sizes else 0} 页")
    print(f"{'臂':6s}{'R@1':>8s}{'R@3':>8s}{'R@5':>8s}")
    for name, label in (("A15", "A15 原版(双路30+行标签+unified CE)"), ("O", "我们现状(稠密60+narrative CE)")):
        print(f"{name:6s}" + "".join(f"{100*hits[name][K]/n_gold:7.1f}%" for K in (1, 3, 5)), label)
    print(f"\n@5 只有 A15 中 {pair[5][0]}｜只有现状中 {pair[5][1]}")
    json.dump({"n": n_gold, "hits": hits, "pair_at5": pair,
               "median_union": int(np.median(sizes)) if sizes else 0},
              open("pilot_a15.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
