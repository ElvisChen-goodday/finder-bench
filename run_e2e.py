"""端到端生成：两臂（gold 金标上下文 / ret 检索 top-k），Qwen4 生成，落盘答案。

用法：
  Q4_KEY=... python run_e2e.py --arm gold|ret --n 200 --k 5 --conc 6
输出：arm_{arm}.jsonl  {qid, category, question, contexts, doc_ids, answer, usage, secs}
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import q4

SYS = ("You are a financial analyst answering from a company's 10-K excerpt. "
       "Answer in at most 90 words. Use ONLY the provided context; quote the exact "
       "figures and wording you rely on. If the context does not contain the answer, "
       "say 'The provided context does not answer this.'")


def build_retrieval():
    import entity as E
    import numpy as np
    import search as S

    d = S.load()
    S.encoder()          # 主线程预热：threads 里并发 import transformers 会触发懒加载竞态
    meta, pages, V = d["meta"], d["pages"], d["vecs"]
    NEG = __import__("re").compile(r"exhibit\s+index|table\s+of\s+contents|^\s*signatures\s*$",
                                   __import__("re").I | __import__("re").M)
    neg = np.zeros(len(meta), dtype=bool)
    for i, p in enumerate(pages):
        if NEG.search(p["text"]) or (p["n_tables"] == 0 and len(p["text"]) < 900):
            neg[i] = True
    tick_idx = {}
    for i, m in enumerate(meta):
        tick_idx.setdefault(m["ticker"], []).append(i)
    tick_arr = {t: np.array(v, dtype=np.int32) for t, v in tick_idx.items()}
    ents = E.Entity()

    def get(q, k):
        qv = S.embed([q])[0]
        sc = V.astype(np.float32) @ qv
        hit, _ = ents.find(q)
        hit = [t for t in hit if t in tick_arr]
        if hit:
            sc[np.concatenate([tick_arr[t] for t in hit])] += 0.15
        sc[neg] -= 0.10
        top = np.argsort(-sc)[:k]
        return [pages[i]["text"] for i in top], [meta[i]["doc_id"] for i in top]

    return get


def one(item, arm, k, get):
    t0 = time.time()
    if arm == "gold":
        ctxs = [x if isinstance(x, str) else x.get("text", "") for x in item["references"]]
        doc_ids = []
    else:
        ctxs, doc_ids = get(item["text"], k)
    ctx = "\n\n---\n\n".join(f"[page {i+1}]\n{c}" for i, c in enumerate(ctxs))
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION: {item['text']}"}]
    ans, usage = q4.chat(msgs, max_tokens=600)
    return {"qid": item["qid"], "category": item["category"], "question": item["text"],
            "contexts": ctxs, "doc_ids": doc_ids, "answer": ans, "usage": usage,
            "secs": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="ret", choices=["gold", "ret"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--conc", type=int, default=6)
    ap.add_argument("--repair", action="store_true", help="只重跑空答案的题")
    a = ap.parse_args()

    items = [json.loads(l) for l in open("sampled_qual.jsonl", encoding="utf-8")][:a.n]
    get = build_retrieval() if a.arm == "ret" else None
    out = Path(f"arm_{a.arm}.jsonl")
    done = set()
    if out.exists():
        if a.repair:
            recs = [json.loads(l) for l in out.open(encoding="utf-8")]
            bad = {r["qid"] for r in recs if not r["answer"]}
            keep = [r for r in recs if r["answer"]]
            with out.open("w", encoding="utf-8") as f:
                for r in keep:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"修复模式：删掉 {len(bad)} 条空答案")
            done = {r["qid"] for r in keep}
        else:
            done = {json.loads(l)["qid"] for l in out.open(encoding="utf-8")}
            print(f"续跑：已完成 {len(done)}")
    todo = [x for x in items if x["qid"] not in done]
    print(f"臂={a.arm}｜待生成 {len(todo)}｜并发 {a.conc}", flush=True)

    t0, ok, fail = time.time(), 0, 0
    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(a.conc) as ex:
        futs = {ex.submit(one, it, a.arm, a.k, get): it for it in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            if not r["answer"]:
                fail += 1
            else:
                ok += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(todo)}｜成功 {ok} 失败 {fail}｜{el/i:.1f}s/题"
                      f"｜eta {(len(todo)-i)*el/i/60:.1f} min", flush=True)
    print(f"完成：成功 {ok}｜失败 {fail}｜{(time.time()-t0)/60:.1f} min → {out}")


if __name__ == "__main__":
    main()
