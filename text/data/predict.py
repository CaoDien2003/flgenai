import argparse, os, sys
_PRIV = os.path.expanduser("~/kt/pylibs")
if os.path.isdir(_PRIV) and _PRIV not in sys.path:
    sys.path.append(_PRIV)
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("text", nargs="*")
ap.add_argument("--model", default=os.path.expanduser("~/kt/split_noniid/server_model/best"))
ap.add_argument("--csv", default=None)
A = ap.parse_args()

tok = AutoTokenizer.from_pretrained(A.model)
mdl = AutoModelForSequenceClassification.from_pretrained(A.model).eval()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); mdl.to(dev)

@torch.no_grad()
def predict(texts, bs=128):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], truncation=True, padding=True, max_length=64, return_tensors="pt").to(dev)
        out.append(torch.softmax(mdl(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.float(), -1).cpu())
    return torch.cat(out)

if A.csv:
    import pandas as pd
    df = pd.read_csv(os.path.expanduser(A.csv)).dropna(subset=["text", "label"])
    pred = [mdl.config.id2label[i] for i in predict(df.text.astype(str).tolist()).argmax(1).tolist()]
    df["pred"] = pred
    print(f"accuracy on {len(df)} samples: {(df.pred == df.label).mean():.4f}")
    rec = df.assign(ok=df.pred == df.label).groupby("label").ok.agg(["mean", "size"]).sort_values("size", ascending=False)
    print("recall of the 10 biggest classes:\n", rec.head(10).round(3).to_string())
else:
    texts = A.text or [sys.stdin.read()]
    for t, p in zip(texts, predict(texts)):
        top = p.topk(3)
        print(t[:80], "->", ", ".join(f"{mdl.config.id2label[i.item()]} {v:.2f}" for v, i in zip(top.values, top.indices)))