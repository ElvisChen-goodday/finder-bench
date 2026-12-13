"""页级向量库：pages.jsonl → BGE-M3 单向量/页（A15 口径：一页一个向量）。

用法：python build_index.py [max_len] [batch]
输出：
  vectors.npy   [N,1024] fp16，L2 归一化
  meta.jsonl    {i, doc_id, ticker, year, page, nchars, n_tables}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import argparse

_ap = argparse.ArgumentParser(description="Encode every page with BGE-M3 into vectors.npy.")
_ap.add_argument("maxlen", nargs="?", type=int, default=1024, help="token budget per page (default 1024)")
_ap.add_argument("batch", nargs="?", type=int, default=32, help="encode batch size (default 32)")
_a = _ap.parse_args()
MAXLEN, BATCH = _a.maxlen, _a.batch
BGE = "BAAI/bge-m3"


def main():
    import torch
    from transformers import AutoModel, AutoTokenizer

    pages = [json.loads(l) for l in open("pages.jsonl", encoding="utf-8")]
    print(f"页 {len(pages):,}｜max_len={MAXLEN} batch={BATCH}", flush=True)

    tok = AutoTokenizer.from_pretrained(BGE)
    mdl = AutoModel.from_pretrained(BGE, dtype=torch.bfloat16, device_map="cuda").eval()

    vecs = np.zeros((len(pages), 1024), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(pages), BATCH):
            batch = pages[s:s + BATCH]
            enc = tok([p["text"] or " " for p in batch], padding=True, truncation=True,
                      max_length=MAXLEN, return_tensors="pt").to("cuda")
            v = mdl(**enc).last_hidden_state[:, 0].float()
            v = torch.nn.functional.normalize(v, dim=-1)
            vecs[s:s + len(batch)] = v.cpu().numpy().astype(np.float16)
            done = s + len(batch)
            if (s // BATCH) % 200 == 0:
                el = time.time() - t0
                print(f"  {done:,}/{len(pages):,}｜{done/el:.0f} 页/秒"
                      f"｜eta {(len(pages)-done)/max(done/el,1e-9)/60:.0f} min", flush=True)

    np.save("vectors.npy", vecs)
    with open("meta.jsonl", "w", encoding="utf-8") as f:
        for i, p in enumerate(pages):
            f.write(json.dumps({"i": i, "doc_id": p["doc_id"], "ticker": p["ticker"],
                                "year": p["year"], "page": p["page"],
                                "nchars": p["nchars"], "n_tables": p["n_tables"]},
                               ensure_ascii=False) + "\n")
    print(f"完成：{vecs.shape}｜{Path('vectors.npy').stat().st_size/1e6:.0f} MB"
          f"｜{(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
