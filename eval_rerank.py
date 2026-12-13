"""测试集上的 reranker 对比（纯检索，不调 LLM）。

步骤：
  1) 574 题里抽 N 题（分层）
  2) 探针在「稠密 top-200 ∪ 实体报告全页」里定位唯一金标页（≈70% 可定位）
  3) 三个 CE 分别在稠密 top-60 上重排 → Recall@1/3/5（金标页）
输出：rerank_eval.json
"""
import argparse
import collections
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np

NORM = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
NEG = re.compile(r"exhibit\s+index|table\s+of\s+contents|^\s*signatures\s*$", re.I | re.M)
TPL = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
       "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
       "<|im_end|>\n<|im_start|>user\n<Instruct>: {ins}\n<Query>: {q}\n<Document>: {d}"
       "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
INS = "Given a financial question, retrieve the report page that contains the answer"
YES, NO = 9693, 2152


def probes(ref, n=150, k=4):
    r = NORM(ref)
    if len(r) < n:
        return []
    if len(r) < 2 * n:
        return [r]
    step = max(1, (len(r) - n) // k)
    return [r[i:i + n] for i in range(0, len(r) - n + 1, step)][:k]


def load_ce(path, base=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if os.path.exists(os.path.join(path, "adapter_config.json")):
        from peft import PeftModel
        if not base or not os.path.isdir(base):
            raise SystemExit(f"{path} 是 LoRA 适配器，需要 --base 指向本地基座目录")
        tok = AutoTokenizer.from_pretrained(base)
        mdl = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda")
        mdl = PeftModel.from_pretrained(mdl, path).merge_and_unload()
        return tok, mdl.eval()
    tok = AutoTokenizer.from_pretrained(path)
    mdl = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")
    return tok, mdl.eval()


def ce_scores(torch, tok, mdl, q, texts, max_len=1024, batch=16):
    pairs = []
    for i, t in enumerate(texts):
        parts = [t] if len(t) <= 3200 else [t[:len(t) // 2], t[len(t) // 2:]]
        for ch in parts:
            pairs.append((i, ch[:3200]))
    sc = {}
    with torch.no_grad():
        for s in range(0, len(pairs), batch):
            b = pairs[s:s + batch]
            enc = tok([TPL.format(ins=INS, q=q, d=d) for _, d in b], return_tensors="pt",
                      padding=True, truncation=True, max_length=max_len,
                      add_special_tokens=False).to("cuda")
            hs = mdl.model(**enc).last_hidden_state
            idx = enc["attention_mask"].sum(1) - 1
            lg = mdl.lm_head(hs[torch.arange(len(b)), idx])
            v = (lg[:, YES] - lg[:, NO]).float().cpu().numpy()
            for (i, _), x in zip(b, v):
                sc[i] = max(sc.get(i, -9e9), float(x))
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--cand", type=int, default=60)
    a = ap.parse_args()

    import entity as E
    import search as S
    import torch

    items = [json.loads(l) for l in open("test_locked.jsonl", encoding="utf-8")]
    by = collections.defaultdict(list)
    for it in items:
        by[it["category"]].append(it)
    rng = random.Random(2027)
    per = a.n // len(by)
    pick = []
    for c, lst in sorted(by.items()):
        rng.shuffle(lst)
        pick += lst[:per]
    print(f"测试题 {len(items)}｜抽 {len(pick)}", flush=True)

    d = S.load()
    S.encoder()
    meta, pages, V = d["meta"], d["pages"], d["vecs"]
    npages = [NORM(p["text"]) for p in pages]
    ents = E.Entity()
    tick = {}
    for i, m in enumerate(meta):
        tick.setdefault(m["ticker"], []).append(i)
    tick = {t: np.array(v, dtype=np.int32) for t, v in tick.items()}
    bad = np.array([bool(NEG.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                    for p in pages])

    models = {
        "base": ("D:/RAG/table_qa/models/qwen3_reranker_base", None),
        "unified": ("D:/RAG/table_qa/models/qwen3_reranker_unified", None),
        "narrative": ("./ce_narrative", "D:/RAG/table_qa/models/qwen3_reranker_base"),
    }
    loaded = {}
    for name, (path, base) in models.items():
        loaded[name] = load_ce(path, base)
        print(f"[CE] {name} loaded", flush=True)

    hits = {m: {1: 0, 3: 0, 5: 0} for m in models}
    n_gold = 0
    t0 = time.time()
    for k, it in enumerate(pick, 1):
        ps = probes(it["references"][0] if isinstance(it["references"][0], str)
                    else it["references"][0].get("text", ""))
        if not ps:
            continue
        qv = S.embed([it["text"]])[0]
        sc = V.astype(np.float32) @ qv
        hit, _ = ents.find(it["text"])
        hit = [t for t in hit if t in tick]
        if hit:
            sc[np.concatenate([tick[t] for t in hit])] += 0.15
        sc[bad] -= 0.10
        top200 = np.argsort(-sc)[:200]
        cand_gold = set(int(i) for i in top200)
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

        cand = [int(i) for i in np.argsort(-sc)[: a.cand]]
        texts = [pages[i]["text"] for i in cand]
        for name, (tok, mdl) in loaded.items():
            cs = ce_scores(torch, tok, mdl, it["text"], texts)
            cs = {cand[i]: v for i, v in cs.items()}        # 局部下标 → 全局页号
            coarse = {p: r for r, p in enumerate(cand)}
            ce_rank = {p: r for r, (p, _) in enumerate(sorted(cs.items(), key=lambda x: -x[1]))}
            fused = {p: 0.5 / (60 + coarse[p]) + 0.5 / (60 + ce_rank[p]) for p in cs}
            order = [p for p, _ in sorted(fused.items(), key=lambda x: -x[1])][:5]
            for K in (1, 3, 5):
                if gold in order[:K]:
                    hits[name][K] += 1
        if k % 20 == 0:
            el = time.time() - t0
            print(f"  {k}/{len(pick)}｜金标 {n_gold}｜{el/k:.1f}s/题"
                  f"｜eta {(len(pick)-k)*el/k/60:.0f} min", flush=True)

    print(f"\n有金标页的题 {n_gold}")
    print(f"{'模型':12s}{'R@1':>8s}{'R@3':>8s}{'R@5':>8s}")
    for name in models:
        print(f"{name:12s}" + "".join(f"{100*hits[name][K]/max(n_gold,1):7.1f}%" for K in (1, 3, 5)))
    json.dump({"n": n_gold, "hits": hits,
               "recall": {m: {k: hits[m][k] / max(n_gold, 1) for k in (1, 3, 5)} for m in models}},
              open("rerank_eval.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
