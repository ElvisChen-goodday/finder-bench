"""估算把 RAGAS 判官换成 DeepSeek 的成本：精确统计 679 题的输入 token，输出按结构保守估。"""
import json
import tiktoken

import q4
import ragas_batch as RB

enc = tiktoken.get_encoding("cl100k_base")
CALLS = []


def fake_chat(messages, **kw):
    txt = "".join(m["content"] for m in messages)
    CALLS.append({"kind": CALLS_KIND[0], "tok": len(enc.encode(txt)), "max": kw.get("max_tokens")})
    return "{}", {}


CALLS_KIND = [""]
q4.chat = fake_chat

rows = [json.loads(l) for l in open("arm_mix679.jsonl", encoding="utf-8") if json.loads(l)["answer"]][:679]
gold = {json.loads(l)["qid"]: json.loads(l) for l in open("gold_mixed.jsonl", encoding="utf-8")}

per_q = []
for r in rows:
    n0 = len(CALLS)
    q, ans, ctxs = r["question"], r["answer"], r["contexts"]
    ctx = "\n\n".join(ctxs)
    ref = gold[r["qid"]]["gold"]
    CALLS_KIND[0] = "faith";      RB.faithfulness(ans, ctx)
    CALLS_KIND[0] = "recall";     RB.context_recall(ref, ctx)
    CALLS_KIND[0] = "precision";  RB.context_precision(q, ref, ctxs)
    CALLS_KIND[0] = "correct";    RB.answer_correctness(ans, ref)
    per_q.append(sum(c["tok"] for c in CALLS[n0:]))

tot = sum(c["tok"] for c in CALLS)
print(f"题目 {len(per_q)}｜调用 {len(CALLS)}")
for k in ("faith", "recall", "precision", "correct"):
    v = [c["tok"] for c in CALLS if c["kind"] == k]
    v.sort()
    print(f"  {k:10s} n={len(v):4d}  均值 {sum(v)/len(v):7.0f}  "
          f"中位 {v[len(v)//2]:6d}  p90 {v[int(len(v)*.9)]:6d}  max {v[-1]:6d}")
print(f"输入 token 合计 {tot:,}｜每题 {tot/len(per_q):.0f}")
print(f"每题输入分布 p50 {sorted(per_q)[len(per_q)//2]:,}｜p90 {sorted(per_q)[int(len(per_q)*.9)]:,}")

# 输出：按 JSON 结构保守估（faith/recall 8 条 claim，prec/correct 短 JSON）
OUT = {"faith": 300, "recall": 300, "precision": 25, "correct": 25}
out_tot = sum(OUT[c["kind"]] for c in CALLS)
print(f"输出 token 估 {out_tot:,}（faith/recall 各 300，其余 25）")

# DeepSeek deepseek-chat 定价（USD / 1M token）：输入未命中 0.28，命中 0.028，输出 0.42
for label, (pr_in, pr_out) in {"缓存未命中": (0.28, 0.42), "假设50%命中": (0.154, 0.42)}.items():
    usd = tot / 1e6 * pr_in + out_tot / 1e6 * pr_out
    print(f"  {label}: ${usd:.2f}  ≈ ¥{usd*7.1:.1f}")
