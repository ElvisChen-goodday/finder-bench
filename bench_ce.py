"""CE 吞吐基准：不同 batch / max_len 下的 pairs-per-second。"""
import json
import time

import torch
from eval_rerank import load_ce

TOK, MDL = load_ce("./ce_narrative", "D:/RAG/table_qa/models/qwen3_reranker_base")
pages = [json.loads(l)["text"] for l in open("pages.jsonl", encoding="utf-8")][:600]
q = "What was the change in net sales between 2022 and 2023?"


def run(batch, max_len, n=512, lens=3200):
    pairs = [(q, pages[i % 600][:lens]) for i in range(n)]
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, n, batch):
            ch = pairs[s:s + batch]
            inp = [f"<Instruct>: Given a web search query, retrieve relevant passages that answer "
                   f"the query.\n<Query>: {a}\n<Document>: {b}" for a, b in ch]
            enc = TOK(inp, padding=True, truncation=True, max_length=max_len,
                      return_tensors="pt").to("cuda")
            lg = MDL(**enc, logits_to_keep=1).logits[:, -1, :]
            _ = torch.sigmoid(lg[:, 9693].float() - lg[:, 2152].float())
    el = time.time() - t0
    print(f"batch {batch:4d} max_len {max_len:5d} → {n/el:6.1f} 对/秒（{el:.1f}s / {n} 对）", flush=True)


for b in (32, 64, 128):
    run(b, 1024)
run(128, 768)
run(64, 768)
