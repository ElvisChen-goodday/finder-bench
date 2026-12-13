"""用 eval_rerank 的真实模板测 CE 吞吐，确定 574 跑批的最优 batch。"""
import json
import time

import torch
from eval_rerank import INS, NO, TPL, YES, load_ce

tok, mdl = load_ce("./ce_narrative", "D:/RAG/table_qa/models/qwen3_reranker_base")
pages = [json.loads(l)["text"] for l in open("pages.jsonl", encoding="utf-8")][:400]
q = "What was the change in net sales between 2022 and 2023?"


def run(b, n=192):
    pairs = [(q, pages[i % 400][:3200]) for i in range(n)]
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, b):
            ch = pairs[s:s + b]
            enc = tok([TPL.format(ins=INS, q=a, d=d) for a, d in ch], return_tensors="pt",
                      padding=True, truncation=True, max_length=1024,
                      add_special_tokens=False).to("cuda")
            hs = mdl.model(**enc).last_hidden_state
            idx = enc["attention_mask"].sum(1) - 1
            lg = mdl.lm_head(hs[torch.arange(len(ch)), idx])
            _ = lg[:, YES] - lg[:, NO]
    print(f"batch {b:3d} → {n/(time.time()-t0):5.1f} 对/秒", flush=True)


for b in (16, 32, 48, 64):
    run(b)
