"""在远端微调 Qwen3-Reranker-0.6B（LoRA），训练目标 = yes/no 单 token 交叉熵。

与推理完全同口径：同一模板、同一 YES/NO token、同一 max_len。
用法：python train_ce.py            # 默认读 ./train_pairs.jsonl，写 ./ce_narrative
      python train_ce.py --pairs p.jsonl --out ce_x --epochs 2
"""
import argparse

import config
import json
import math
import os
import time

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

TPL = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
       "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
       "<|im_end|>\n<|im_start|>user\n<Instruct>: {ins}\n<Query>: {q}\n<Document>: {d}"
       "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
INS = "Given a financial question, retrieve the report page that contains the answer"


class Pairs(Dataset):
    def __init__(self, rows, tok, max_len):
        self.rows, self.tok, self.max_len = rows, tok, max_len
        self.yes = tok.encode("yes", add_special_tokens=False)[0]
        self.no = tok.encode("no", add_special_tokens=False)[0]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        text = TPL.format(ins=INS, q=r["query"], d=r["doc"][:6000])
        ids = self.tok(text, truncation=True, max_length=self.max_len,
                       add_special_tokens=False)["input_ids"]
        ids = ids + [self.yes if r["label"] == 1 else self.no]
        return ids


def collate(batch, pad_id):
    L = max(len(x) for x in batch)
    ids = [x + [pad_id] * (L - len(x)) for x in batch]
    att = [[1] * len(x) + [0] * (L - len(x)) for x in batch]
    lab = [-100] * L
    return (torch.tensor(ids), torch.tensor(att), torch.tensor(lab))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.CE_BASE,
                    help="Qwen3-Reranker-0.6B; default comes from config.CE_BASE "
                         "(FINDER_MODELS/qwen3_reranker_base)")
    ap.add_argument("--pairs", default="train_pairs.jsonl")
    ap.add_argument("--out", default=config.CE_NARRATIVE)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.pairs, encoding="utf-8")]
    if a.limit:
        rows = rows[: a.limit]
    print(f"pairs {len(rows)}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    mdl.gradient_checkpointing_enable()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    mdl = get_peft_model(mdl, cfg)
    mdl.print_trainable_parameters()

    ds = Pairs(rows, tok, a.max_len)
    dl = DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=2,
                    collate_fn=lambda b: collate(b, tok.pad_token_id))

    opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=a.lr)
    steps = math.ceil(len(dl) / a.accum) * max(1, int(a.epochs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 1))
    print(f"steps ≈ {steps}｜bs {a.bs}×{a.accum}", flush=True)

    t0, step, run = time.time(), 0, 0.0
    for ep in range(max(1, int(a.epochs))):
        for i, (ids, att, _) in enumerate(dl):
            ids, att = ids.cuda(), att.cuda()
            logits = mdl(input_ids=ids, attention_mask=att, logits_to_keep=2).logits  # [B,2,V]
            last = att.sum(1) - 1                                   # yes/no 的位置
            target = ids[torch.arange(ids.size(0)), last]             # yes/no token id
            pos_logits = logits[:, 0, :]                              # 位置 last-1 的预测
            loss = torch.nn.functional.cross_entropy(pos_logits, target) / a.accum
            loss.backward()
            run += loss.item()
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in mdl.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0:
                    el = time.time() - t0
                    print(f"  step {step}｜loss {run/25:.4f}｜{el/step:.2f}s/step"
                          f"｜eta {(steps-step)*el/step/60:.0f} min", flush=True)
                    run = 0.0
                    if step % 200 == 0:
                        mdl.save_pretrained(a.out)
                        print(f"  saved → {a.out}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    mdl.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print(f"完成：{step} 步，{(time.time()-t0)/60:.1f} 分钟 → {a.out}", flush=True)


if __name__ == "__main__":
    main()
