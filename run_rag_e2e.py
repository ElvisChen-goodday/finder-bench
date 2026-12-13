"""统一入口：路由 → 分派 CE → 分派答案契约 → 生成（评分统一用 RAGAS）。

检索：稠密 top-60 + 实体 +0.15 − 负向页 0.10（两路由共享）
CE  ：numeric → reranker_number ｜ narrative → reranker_narrative（RRF α=0.5）
契约：numeric → ANSWER: <number> ｜ narrative → ≤90 词 + 引原文

用法：python run_rag_e2e.py --items test_locked.jsonl --n 574 --tag ragtext [--route text|num|auto]
输出：arm_{tag}.jsonl（含 contexts，供 ragas_batch 使用）
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import q4
import route as R

NEG = __import__("re").compile(r"exhibit\s+index|table\s+of\s+contents|^\s*signatures\s*$",
                               __import__("re").I | __import__("re").M)

SYS_TEXT = ("You are a financial analyst answering from a company's 10-K excerpt. "
            "Answer in at most 90 words. Use ONLY the provided context; quote the exact "
            "figures and wording you rely on. If the context does not contain the answer, "
            "say 'The provided context does not answer this.'")

SYS_NUM = ("You are a financial analyst. You are given pages from a company's annual report (10-K) "
           "in markdown. Answer the question with a single numeric answer. If the question asks "
           "for a percentage, answer in percent (e.g. 12.77 not 0.1277). Be brief: at most one "
           "short calculation, then the final line: ANSWER: <number>")
SHOT_NUM = ("Q: A company reported net sales of $1,200 million in 2023 and $1,000 million in 2022. "
            "What was the percentage increase in net sales?\n"
            "A: (1200 - 1000) / 1000 * 100 = 20.0\nANSWER: 20.0")

CE_PATH = {"number": "D:/RAG/table_qa/models/qwen3_reranker_number",
           "narrative": "./ce_narrative"}
CE_BASE = "D:/RAG/table_qa/models/qwen3_reranker_base"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="test_locked.jsonl")
    ap.add_argument("--n", type=int, default=574)
    ap.add_argument("--tag", default="ragtext")
    ap.add_argument("--route", default="auto", choices=["auto", "text", "num"])
    ap.add_argument("--cand", type=int, default=60)
    ap.add_argument("--retrieval", default="auto", choices=["auto", "dense", "dual"])
    a = ap.parse_args()
    a.dual_num = a.retrieval == "dual" or (a.retrieval == "auto" and a.route in ("num", "auto"))

    import entity as E
    import search as S
    import torch
    from eval_rerank import ce_scores, load_ce

    items = [json.loads(l) for l in open(a.items, encoding="utf-8")][: a.n]
    out = Path(f"arm_{a.tag}.jsonl")
    done = set()
    if out.exists():
        done = {json.loads(l)["qid"] for l in out.open(encoding="utf-8")}
    todo = [x for x in items if x["qid"] not in done]
    print(f"待生成 {len(todo)}｜路由 {a.route}", flush=True)

    d = S.load()
    S.encoder()
    meta, pages, V = d["meta"], d["pages"], d["vecs"]
    ents = E.Entity()
    tick = {}
    for i, m in enumerate(meta):
        tick.setdefault(m["ticker"], []).append(i)
    tick = {t: np.array(v, dtype=np.int32) for t, v in tick.items()}
    bad = np.array([bool(NEG.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                    for p in pages])

    ces = {"number": load_ce(CE_PATH["number"], None),
           "narrative": load_ce(CE_PATH["narrative"], CE_BASE)}
    print("[CE] number + narrative loaded", flush=True)
    from dualpath import DualPath
    DP = DualPath() if a.dual_num else None
    if DP:
        print("[retrieval] 数值路由用 A15 双路", flush=True)

    stat = {"numeric": 0, "narrative": 0}
    t0 = time.time()
    with out.open("a", encoding="utf-8") as f:
        for k, it in enumerate(todo, 1):
            q = it["text"]
            if a.route == "text":
                rt, how = "narrative", "forced"
            elif a.route == "num":
                rt, how = "numeric", "forced"
            else:
                rt, _raw, _conf, how = R.route(it["qid"], q)
            stat[rt] += 1

            qv = S.embed([q])[0]
            sc = V.astype(np.float32) @ qv
            hit, _ = ents.find(q)
            hit = [t for t in hit if t in tick]
            if hit:
                sc[np.concatenate([tick[t] for t in hit])] += 0.15
            sc[bad] -= 0.10
            if DP is not None and rt == "numeric":
                cand = DP.dual(q, hit, sc)
            else:
                cand = [int(i) for i in np.argsort(-sc)[: a.cand]]
            cs = ce_scores(torch, *ces[{"numeric": "number", "narrative": "narrative"}[rt]],
                           q, [pages[i]["text"] for i in cand])
            cs = {cand[i]: v for i, v in cs.items()}
            coarse = {p: r for r, p in enumerate(cand)}
            cr = {p: r for r, (p, _) in enumerate(sorted(cs.items(), key=lambda x: -x[1]))}
            fused = {p: 0.5 / (60 + coarse[p]) + 0.5 / (60 + cr[p]) for p in cs}
            top = [p for p, _ in sorted(fused.items(), key=lambda x: -x[1])[:5]]
            ctxs = [pages[p]["text"] for p in top]

            body = "\n\n---\n\n".join(f"[page {i+1}]\n{c}" for i, c in enumerate(ctxs))
            if rt == "numeric":
                msgs = [{"role": "system", "content": SYS_NUM},
                        {"role": "user", "content": f"{SHOT_NUM}\n\n--- Document ---\n{body}\n\nQuestion: {q}"}]
                cap = 512
            else:
                msgs = [{"role": "system", "content": SYS_TEXT},
                        {"role": "user", "content": f"CONTEXT:\n{body}\n\nQUESTION: {q}"}]
                cap = 600
            ans, usage = q4.chat(msgs, max_tokens=cap)
            f.write(json.dumps({"qid": it["qid"], "category": it["category"], "question": q,
                                "route": rt, "how": how, "doc_ids": [meta[p]["doc_id"] for p in top],
                                "contexts": ctxs, "answer": ans, "usage": usage,
                                "secs": round(time.time() - t0, 1)},
                               ensure_ascii=False) + "\n")
            f.flush()
            if k % 20 == 0:
                el = time.time() - t0
                print(f"  {k}/{len(todo)}｜numeric {stat['numeric']} narrative {stat['narrative']}"
                      f"｜{el/k:.1f}s/题｜eta {(len(todo)-k)*el/k/60:.0f} min", flush=True)
    print(f"完成：{stat}｜{(time.time()-t0)/60:.1f} min → {out}")


if __name__ == "__main__":
    main()
