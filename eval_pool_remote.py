"""远端执行：三种候选池上跑纯 CE 排序，报 R@1/3/5。

只做 GPU 推理，不需要装 BGE-M3。输入 pages.jsonl（行号 = 页下标）、prep_pools.jsonl。
每个问题只对三种池的并集算一次 CE，再在各池内部排序，省算力。

用法：
  python eval_pool_remote.py --model /workspace/finder/ce_narrative --base /workspace/models/Qwen3-Reranker-0.6B
"""
import argparse
import json
import os
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

JUDGE = {"yes": 9693, "no": 2152}


def load_ce(path, base=None):
    tok = AutoTokenizer.from_pretrained(base or path, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(base or path, dtype=torch.bfloat16,
                                               device_map="cuda", trust_remote_code=True).eval()
    if base and os.path.exists(os.path.join(path, "adapter_config.json")):
        from peft import PeftModel
        mdl = PeftModel.from_pretrained(mdl, path).eval()
    return tok, mdl


def ce_scores(tok, mdl, q, texts, max_len=1024, batch=48):
    pairs = []
    for i, t in enumerate(texts):
        parts = [t] if len(t) <= 3200 else [t[:len(t) // 2], t[len(t) // 2:]]
        for ch in parts:
            pairs.append((i, ch[:3200]))
    out = {}
    with torch.inference_mode():
        for s in range(0, len(pairs), batch):
            chunk = pairs[s:s + batch]
            inp = [f"<Instruct>: Given a web search query, retrieve relevant passages that "
                   f"answer the query.\n<Query>: {q}\n<Document>: {t}" for _, t in chunk]
            enc = tok(inp, padding=True, truncation=True, max_length=max_len,
                      return_tensors="pt").to("cuda")
            logits = mdl(**enc, logits_to_keep=1).logits[:, -1, :]
            yes = logits[:, JUDGE["yes"]].float()
            no = logits[:, JUDGE["no"]].float()
            sc = torch.sigmoid(yes - no).float().cpu().tolist()
            for (i, _), v in zip(chunk, sc):
                out[i] = max(out.get(i, 0.0), v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/finder/ce_narrative")
    ap.add_argument("--base", default="/workspace/models/Qwen3-Reranker-0.6B")
    ap.add_argument("--pages", default="pages.jsonl")
    ap.add_argument("--prep", default="prep_pools.jsonl")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--out", default="pool_result.json")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    print("[CE] loading", flush=True)
    tok, mdl = load_ce(a.model, a.base)
    print("[CE] ok", flush=True)

    texts = [json.loads(l)["text"] for l in open(a.pages, encoding="utf-8")]
    rows = [json.loads(l) for l in open(a.prep, encoding="utf-8")]
    if a.limit:
        rows = rows[: a.limit]
    print(f"页 {len(texts)}｜题 {len(rows)}", flush=True)

    POOLS = ["dense60", "dense100", "union"]
    rec = {p: {1: 0, 3: 0, 5: 0} for p in POOLS}
    sizes = {p: [] for p in POOLS}
    n_gold, t0 = 0, time.time()
    detail = []

    for k, r in enumerate(rows, 1):
        if r["gold"] is None:
            continue
        g, q = r["gold"], r["q"]
        cand = sorted(set().union(*[set(r["pools"][p]) for p in POOLS]))
        sc = ce_scores(tok, mdl, q, [texts[i] for i in cand], batch=a.batch)
        ce = {cand[i]: v for i, v in sc.items()}
        n_gold += 1
        row = {"qid": r["qid"], "gold": g}
        for p in POOLS:
            ids = r["pools"][p]
            order = sorted(ids, key=lambda x: -ce.get(x, 0.0))
            sizes[p].append(len(ids))
            pr = order.index(g) + 1 if g in order else 999
            row[p] = pr
            for K in (1, 3, 5):
                rec[p][K] += pr <= K
        detail.append(row)
        if k % 25 == 0:
            el = time.time() - t0
            print(f"  {k}/{len(rows)}｜金标 {n_gold}｜{el/k:.2f}s/题"
                  f"｜eta {(len(rows)-k)*el/k/60:.0f} min", flush=True)

    n = n_gold
    print(f"\n金标 {n} 题（纯 CE 排序）")
    print(f"{'池':12s}{'页数中位':>10s}{'R@1':>8s}{'R@3':>8s}{'R@5':>8s}")
    for p in POOLS:
        print(f"{p:12s}{statistics.median(sizes[p]):10.0f}"
              + "".join(f"{100*rec[p][K]/n:7.1f}%" for K in (1, 3, 5)))
    json.dump({"n_gold": n, "model": a.model,
               "recall": {p: {K: rec[p][K] / n for K in (1, 3, 5)} for p in POOLS}},
              open(a.out, "w"), indent=1)
    with open(a.out.replace(".json", ".jsonl"), "w", encoding="utf-8") as f:
        for r in detail:
            f.write(json.dumps(r) + "\n")
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
