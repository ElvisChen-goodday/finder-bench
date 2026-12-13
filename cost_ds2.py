"""DeepSeek 判官成本：精确输入 token + 可缓存前缀 + 官方定价（2026-12 现行）。"""
import json
import tiktoken

import q4
import ragas_batch as RB

enc = tiktoken.get_encoding("cl100k_base")
CALLS = []
KIND = [""]


def fake_chat(messages, **kw):
    CALLS.append({"kind": KIND[0], "tok": sum(len(enc.encode(m["content"])) for m in messages)})
    return "{}", {}


q4.chat = fake_chat
rows = [json.loads(l) for l in open("arm_mix679.jsonl", encoding="utf-8") if json.loads(l)["answer"]][:679]
gold = {json.loads(l)["qid"]: json.loads(l) for l in open("gold_mixed.jsonl", encoding="utf-8")}

cacheable = 0
for r in rows:
    n0 = len(CALLS)
    ctx = "\n\n".join(r["contexts"])
    ref = gold[r["qid"]]["gold"]
    KIND[0] = "faith";  RB.faithfulness(r["answer"], ctx)
    KIND[0] = "recall"; RB.context_recall(ref, ctx)
    f = CALLS[n0]["tok"]
    pre = len(enc.encode(f"CONTEXT:\n{ctx[:14000]}\n\n"))
    cacheable += min(pre, f)
    KIND[0] = "precision"; RB.context_precision(r["question"], ref, r["contexts"])
    KIND[0] = "correct";   RB.answer_correctness(r["answer"], ref)

tin = sum(c["tok"] for c in CALLS)
OUT = {"faith": 300, "recall": 300, "precision": 25, "correct": 25}
tout = sum(OUT[c["kind"]] for c in CALLS)
print(f"输入 {tin:,}｜其中可缓存（faith→recall 共享 CONTEXT 前缀）{cacheable:,} "
      f"（{100*cacheable/tin:.1f}%）｜未缓存 {tin-cacheable:,}")
print(f"输出 {tout:,}")

PRICE = {
    "deepseek-flash 高峰": (0.30, 0.006, 1.20),
    "deepseek-flash 低谷": (0.15, 0.003, 0.60),
    "deepseek-v4-pro 高峰": (1.32, 0.044, 3.96),
    "deepseek-v4-pro 低谷": (0.66, 0.022, 1.98),
}
print("\n679 题（2,716 次调用）成本：")
for k, (mi, mh, mo) in PRICE.items():
    usd = (tin - cacheable) / 1e6 * mi + cacheable / 1e6 * mh + tout / 1e6 * mo
    print(f"  {k:22s} ${usd:6.2f}  ≈ ¥{usd*7.15:5.1f}   （无缓存 ${(tin/1e6*mi+tout/1e6*mo):6.2f}）")

print("\n外推（flash 高峰）：")
for n, label in [(5703, "FinDER 全量 5,703"), (448, "单臂 448 论述"), (105, "单臂 105 数值")]:
    sc = n / 679
    usd = ((tin - cacheable) / 1e6 * 0.30 + cacheable / 1e6 * 0.006 + tout / 1e6 * 1.20) * sc
    print(f"  {label:20s} ${usd:6.2f} ≈ ¥{usd*7.15:5.1f}")
