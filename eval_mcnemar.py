"""全量测试集：base vs narrative 的配对 McNemar 检验（纯检索，不调 LLM）。

输出：
  mcnemar.jsonl   逐题 {qid, gold, base_hit5, narr_hit5, base_rank, narr_rank}
  mcnemar.json    汇总 + McNemar 卡方与 p
"""
import collections
import json
import math
import os
import re
import time

import numpy as np

from eval_rerank import NEG, ce_scores, load_ce, probes

MODELS = {"base": ("D:/RAG/table_qa/models/qwen3_reranker_base", None),
          "narrative": ("./ce_narrative", "D:/RAG/table_qa/models/qwen3_reranker_base")}


def mcnemar(b, c):
    """b: base 命中/narrative 未命中；c: 反之。返回 (chi2, p)。"""
    if b + c == 0:
        return 0.0, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p = math.erfc(math.sqrt(chi2 / 2))          # chi2(1) 的上尾
    return chi2, p


def main():
    import entity as E
    import search as S
    import torch

    items = [json.loads(l) for l in open("test_locked.jsonl", encoding="utf-8")]
    d = S.load()
    S.encoder()
    meta, pages, V = d["meta"], d["pages"], d["vecs"]
    npages = [re.sub(r"[^a-z0-9]", "", p["text"].lower()) for p in pages]
    ents = E.Entity()
    tick = {}
    for i, m in enumerate(meta):
        tick.setdefault(m["ticker"], []).append(i)
    tick = {t: np.array(v, dtype=np.int32) for t, v in tick.items()}
    bad = np.array([bool(NEG.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                    for p in pages])

    loaded = {k: load_ce(p, b) for k, (p, b) in MODELS.items()}
    for k in loaded:
        print(f"[CE] {k} loaded", flush=True)

    out = open("mcnemar.jsonl", "w", encoding="utf-8")
    rec = {"base": {1: 0, 3: 0, 5: 0}, "narrative": {1: 0, 3: 0, 5: 0}}
    n_gold, t0 = 0, time.time()
    pairs = {5: [0, 0], 3: [0, 0], 1: [0, 0]}      # [只有 base 中, 只有 narrative 中]

    for k, it in enumerate(items, 1):
        ref = it["references"][0]
        ps = probes(ref if isinstance(ref, str) else ref.get("text", ""))
        if not ps:
            continue
        qv = S.embed([it["text"]])[0]
        sc = V.astype(np.float32) @ qv
        hit, _ = ents.find(it["text"])
        hit = [t for t in hit if t in tick]
        if hit:
            sc[np.concatenate([tick[t] for t in hit])] += 0.15
        sc[bad] -= 0.10

        cand_gold = set(int(i) for i in np.argsort(-sc)[:200])
        for t in hit:
            cand_gold |= set(int(i) for i in tick[t])
        cnt = collections.Counter()
        for i in cand_gold:
            c = sum(1 for p in ps if p in npages[i])
            if c:
                cnt[i] = c
        if not cnt:
            continue
        best = max(cnt.values())
        top = [i for i, c in cnt.items() if c == best]
        if len(top) != 1:
            continue
        gold = top[0]
        n_gold += 1

        cand = [int(i) for i in np.argsort(-sc)[:60]]
        texts = [pages[i]["text"] for i in cand]
        ranks = {}
        for name, (tok, mdl) in loaded.items():
            cs = ce_scores(torch, tok, mdl, it["text"], texts)
            cs = {cand[i]: v for i, v in cs.items()}
            coarse = {p: r for r, p in enumerate(cand)}
            ce_rank = {p: r for r, (p, _) in enumerate(sorted(cs.items(), key=lambda x: -x[1]))}
            fused = {p: 0.5 / (60 + coarse[p]) + 0.5 / (60 + ce_rank[p]) for p in cs}
            order = [p for p, _ in sorted(fused.items(), key=lambda x: -x[1])]
            r = order.index(gold) + 1 if gold in order else 999
            ranks[name] = r
            for K in (1, 3, 5):
                if r <= K:
                    rec[name][K] += 1

        for K in (1, 3, 5):
            b = ranks["base"] <= K
            n = ranks["narrative"] <= K
            if b and not n:
                pairs[K][0] += 1
            if n and not b:
                pairs[K][1] += 1

        out.write(json.dumps({"qid": it["qid"], "category": it["category"],
                              "base_rank": ranks["base"], "narr_rank": ranks["narrative"]},
                             ensure_ascii=False) + "\n")
        if k % 40 == 0:
            el = time.time() - t0
            print(f"  {k}/{len(items)}｜金标 {n_gold}｜{el/k:.1f}s/题"
                  f"｜eta {(len(items)-k)*el/k/60:.0f} min", flush=True)
    out.close()

    print(f"\n有金标页 {n_gold} 题")
    print(f"{'模型':12s}{'R@1':>8s}{'R@3':>8s}{'R@5':>8s}")
    for name in MODELS:
        print(f"{name:12s}" + "".join(f"{100*rec[name][K]/n_gold:7.1f}%" for K in (1, 3, 5)))
    print(f"\n{'K':>3s}{'只有base中':>12s}{'只有narr中':>12s}{'chi2':>8s}{'p':>9s}")
    summ = {}
    for K in (1, 3, 5):
        b, c = pairs[K]
        chi2, p = mcnemar(b, c)
        summ[K] = {"base_only": b, "narr_only": c, "chi2": chi2, "p": p}
        print(f"{K:>3d}{b:12d}{c:12d}{chi2:8.2f}{p:9.4f}")
    json.dump({"n_gold": n_gold, "recall": {m: {K: rec[m][K] / n_gold for K in (1, 3, 5)}
                                            for m in MODELS},
               "mcnemar": summ}, open("mcnemar.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
