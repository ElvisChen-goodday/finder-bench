"""把 5,703 道题编码成 BGE-M3 向量，供分类器训练/评测。"""
import json

import numpy as np
import pyarrow.parquet as pq

import search as S

rows = pq.ParquetFile("finder.parquet").read().to_pylist()
keep = [r for r in rows if r["text"]]
print(f"题目 {len(keep)}", flush=True)

S.encoder()
vecs = []
B = 64
for i in range(0, len(keep), B):
    chunk = [r["text"] for r in keep[i:i + B]]
    vecs.append(S.embed(chunk))
    if (i // B) % 10 == 0:
        print(f"  {i}/{len(keep)}", flush=True)

V = np.vstack(vecs).astype(np.float32)
np.save("q_vectors.npy", V)
with open("q_meta.jsonl", "w", encoding="utf-8") as f:
    for r in keep:
        f.write(json.dumps({"qid": r["_id"], "text": r["text"],
                            "type": r.get("type") or "None",
                            "category": r.get("category")}, ensure_ascii=False) + "\n")
print(f"完成 {V.shape} → q_vectors.npy / q_meta.jsonl")
