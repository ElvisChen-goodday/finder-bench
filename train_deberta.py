"""deberta-v3-small 二分类：题型路由。远端 40G 卡训练，按公司切分。

用法: python train_deberta.py            # 默认 --base 从 FINDER_MODELS 取
      python train_deberta.py --base models/deberta-v3-small --out deberta_route
"""
import argparse

import config
from pathlib import Path
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class DS(Dataset):
    def __init__(self, rows, tok, maxlen):
        self.rows, self.tok, self.maxlen = rows, tok, maxlen

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        e = self.tok(r["text"], truncation=True, max_length=self.maxlen,
                     padding="max_length", return_tensors="pt")
        return {"input_ids": e["input_ids"][0], "attention_mask": e["attention_mask"][0],
                "labels": torch.tensor(r["label"], dtype=torch.long)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="route_ds.jsonl")
    ap.add_argument("--base", default=str(Path(config.MODELS) / "deberta-v3-small"),
                    help="DeBERTa-v3-small; default comes from FINDER_MODELS")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--maxlen", type=int, default=128)
    ap.add_argument("--out", default="deberta_route")
    ap.add_argument("--mult", type=float, default=1.6,
                    help="数值类额外权重倍数；1.0 = 仅平衡不平衡")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    print(f"训练 {len(tr)}（数值 {sum(r['label'] for r in tr)}）"
          f"｜测试 {len(te)}（数值 {sum(r['label'] for r in te)}）", flush=True)

    tok = AutoTokenizer.from_pretrained(a.base)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        a.base, num_labels=2, dtype=torch.float32).cuda()

    dl = DataLoader(DS(tr, tok, a.maxlen), batch_size=a.bs, shuffle=True, num_workers=4)
    opt = torch.optim.AdamW(mdl.parameters(), lr=a.lr, weight_decay=0.01)
    # 类别不平衡：数值题权重更高（FN 代价大）
    n_pos = sum(r["label"] for r in tr)
    n_neg = len(tr) - n_pos
    w = torch.tensor([1.0, a.mult * n_neg / max(n_pos, 1)], device="cuda")
    lossf = torch.nn.CrossEntropyLoss(weight=w)

    t0 = time.time()
    for ep in range(a.epochs):
        mdl.train()
        tot = nb = 0
        for b in dl:
            opt.zero_grad()
            out = mdl(input_ids=b["input_ids"].cuda(), attention_mask=b["attention_mask"].cuda(),
                      labels=b["labels"].cuda())
            loss = lossf(out.logits.float(), b["labels"].cuda())
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        print(f"  epoch {ep+1}/{a.epochs} loss {tot/nb:.4f}｜{(time.time()-t0)/60:.1f} min", flush=True)

    mdl.eval()
    probs, ys = [], []
    dl2 = DataLoader(DS(te, tok, a.maxlen), batch_size=64)
    with torch.no_grad():
        for b in dl2:
            lg = mdl(input_ids=b["input_ids"].cuda(),
                     attention_mask=b["attention_mask"].cuda()).logits
            probs.append(torch.softmax(lg, -1)[:, 1].cpu().numpy())
            ys.append(b["labels"].numpy())
    proba = np.concatenate(probs)
    y = np.concatenate(ys)

    print("\n阈值扫描（测试集 679：574 论述 / 105 数值）")
    print(f"{'thr':>5s}{'acc':>8s}{'P':>7s}{'R':>7s}{'FP':>6s}{'FN':>5s}")
    for thr in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50):
        pred = (proba >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        print(f"{thr:5.2f}{100*(pred==y).mean():7.1f}%{100*tp/max(tp+fp,1):6.1f}%"
              f"{100*tp/max(tp+fn,1):6.1f}%{fp:6d}{fn:5d}")

    mdl.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    np.save(a.out + "_proba.npy", proba)
    np.save(a.out + "_y.npy", y)
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
