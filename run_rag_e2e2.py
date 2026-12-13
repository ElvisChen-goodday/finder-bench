"""统一入口（流水线并行版）：GPU 阶段与 Qwen4 调用重叠，提高 GPU 利用率。

与 run_rag_e2e.py 逻辑一致，区别：
  · 检索 + CE（GPU）在预处理线程池里连续做
  · Qwen4 生成（网络等待）在另一组线程里并发，最多 --workers 个在飞
  · CE batch 默认 32（原来 16），提高 GPU 占用
输出格式与 arm_*.jsonl 完全一致，可直接接 ragas_batch.py。

用法：python run_rag_e2e2.py --items test_num.jsonl --n 105 --tag xxx --route text --workers 3
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import q4
import route as R
from pilot_a15 import bm25, norm_query
from run_rag_e2e import CE_BASE, CE_PATH, NEG, SHOT_NUM, SYS_NUM, SYS_TEXT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="test_locked.jsonl")
    ap.add_argument("--n", type=int, default=574)
    ap.add_argument("--tag", default="pl")
    ap.add_argument("--route", default="auto", choices=["auto", "text", "num"])
    ap.add_argument("--cand", type=int, default=60)
    ap.add_argument("--retrieval", default="auto", choices=["auto", "dense", "dual"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ce-batch", type=int, default=48)
    ap.add_argument("--pool", default="union", choices=["union", "dense"])
    ap.add_argument("--rank", default="ce", choices=["ce", "rrf"])
    a = ap.parse_args()
    a.dual_num = a.retrieval == "dual" or (a.retrieval == "auto" and a.route in ("num", "auto"))

    import entity as E
    import search as S
    import torch
    from eval_rerank import ce_scores, load_ce

    items = [json.loads(l) for l in open(a.items, encoding="utf-8")][: a.n]
    out = Path(f"arm_{a.tag}.jsonl")
    done = {json.loads(l)["qid"] for l in out.open(encoding="utf-8")} if out.exists() else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"待生成 {len(todo)}｜路由 {a.route}｜workers {a.workers}｜CE batch {a.ce_batch}", flush=True)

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
    print("[CE] loaded", flush=True)
    DP = None
    if a.dual_num:
        from dualpath import DualPath
        DP = DualPath()
        print("[retrieval] 数值路由用 A15 双路", flush=True)

    def self_union(q, hit, sc, cap=60):
        """候选池 = 稠密 top-cap ∪ 实体域 BM25 top-cap（去重保序）。"""
        d60 = [int(i) for i in np.argsort(-sc)[:cap]]
        pool = [int(i) for t in hit for i in tick[t]] if hit else [int(i) for i in np.argsort(-sc)[:200]]
        b = bm25(norm_query(q), {p: pages[p]["text"] for p in pool}, pool)
        bm = [pool[j] for j in np.argsort(-b)[:cap]]
        return list(dict.fromkeys(d60 + bm))

    def prepare(it):
        """GPU 阶段：检索 + CE + 选 top5，返回上下文与路由。"""
        q = it["text"]
        if a.route == "text":
            rt, how = "narrative", "forced"
        elif a.route == "num":
            rt, how = "numeric", "forced"
        else:
            rt, _raw, _conf, how = R.route(it["qid"], q)

        qv = S.embed([q])[0]
        sc = V.astype(np.float32) @ qv
        hit, _ = ents.find(q)
        hit = [t for t in hit if t in tick]
        if hit:
            sc[np.concatenate([tick[t] for t in hit])] += 0.15
        sc[bad] -= 0.10
        cand = DP.dual(q, hit, sc) if (DP is not None and rt == "numeric") \
            else [int(i) for i in np.argsort(-sc)[: a.cand]]
        if a.pool == "union" and rt == "narrative":
            cand = self_union(q, hit, sc, a.cand)
        cs = ce_scores(torch, *ces[{"numeric": "number", "narrative": "narrative"}[rt]],
                       q, [pages[i]["text"] for i in cand], batch=a.ce_batch)
        cs = {cand[i]: v for i, v in cs.items()}
        if a.rank == "ce":
            order = [p for p, _ in sorted(cs.items(), key=lambda x: -x[1])]
        else:
            coarse = {p: r for r, p in enumerate(cand)}
            cr = {p: r for r, (p, _) in enumerate(sorted(cs.items(), key=lambda x: -x[1]))}
            fused = {p: 0.5 / (60 + coarse[p]) + 0.5 / (60 + cr[p]) for p in cs}
            order = [p for p, _ in sorted(fused.items(), key=lambda x: -x[1])]
        top = order[:5]
        return {"q": q, "rt": rt, "how": how, "top": top,
                "ctxs": [pages[p]["text"] for p in top],
                "doc_ids": [meta[p]["doc_id"] for p in top]}

    def ask(it, prep):
        body = "\n\n---\n\n".join(f"[page {i+1}]\n{c}" for i, c in enumerate(prep["ctxs"]))
        if prep["rt"] == "numeric":
            msgs = [{"role": "system", "content": SYS_NUM},
                    {"role": "user", "content": f"{SHOT_NUM}\n\n--- Document ---\n{body}\n\nQuestion: {prep['q']}"}]
            cap = 512
        else:
            msgs = [{"role": "system", "content": SYS_TEXT},
                    {"role": "user", "content": f"CONTEXT:\n{body}\n\nQUESTION: {prep['q']}"}]
            cap = 600
        ans, usage = q4.chat(msgs, max_tokens=cap)
        return {"qid": it["qid"], "category": it["category"], "question": prep["q"],
                "route": prep["rt"], "how": prep["how"], "doc_ids": prep["doc_ids"],
                "contexts": prep["ctxs"], "answer": ans, "usage": usage,
                "secs": round(time.time() - t0, 1)}

    stat = {"numeric": 0, "narrative": 0}
    t0 = time.time()
    pending = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool, out.open("a", encoding="utf-8") as f:
        for k, it in enumerate(todo, 1):
            while len(pending) >= a.workers:          # 控制在飞数量
                for i, fut in enumerate(pending):
                    if fut.done():
                        f.write(json.dumps(pending.pop(i).result(), ensure_ascii=False) + "\n")
                        f.flush()
                        break
                else:
                    time.sleep(0.05)
            prep = prepare(it)                        # GPU 阶段（主线程）
            stat[prep["rt"]] += 1
            pending.append(pool.submit(ask, it, prep))
            if k % 20 == 0:
                el = time.time() - t0
                print(f"  {k}/{len(todo)}｜numeric {stat['numeric']} narrative {stat['narrative']}"
                      f"｜{el/k:.2f}s/题｜eta {(len(todo)-k)*el/k/60:.0f} min", flush=True)
        for fut in list(pending):
            f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
    print(f"完成：{stat}｜{(time.time()-t0)/60:.1f} min → {out}")


if __name__ == "__main__":
    main()
