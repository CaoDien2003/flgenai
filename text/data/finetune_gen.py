#!/usr/bin/env python3
"""Merge the client CSVs and LoRA fine-tune the DataGen generator on them.

The training pairs use the same prompt builder as client.py (text_common.build_prompt):
    user      = build_prompt({label_name, tokens})   assistant = a real client text containing those tokens
The output is a merged, ordinary Hugging Face folder:  python3 client.py --gen_model <out_dir>

No peft / accelerate / bitsandbytes needed. Stop the FL run first: training needs the whole GPU.
"""
import os, sys

_PRIV = os.path.expanduser("~/kt/pylibs")
if os.path.isdir(_PRIV) and _PRIV not in sys.path:
    sys.path.append(_PRIV)
os.environ.setdefault("HF_HOME", os.path.expanduser("~/kt/hf_cache"))
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmented VRAM

import argparse, collections, contextlib, json, math, random, re, time

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from text_common import build_prompt, clean_generation, contains_all_words, norm_word

try:
    from text_common import STOPWORDS
except ImportError:
    STOPWORDS = set()
# same extra stop words as server.py, so the training keywords look like the server's Grad-CAM tokens
STOP = set(STOPWORDS) | set("""the and for with that this from have has had was were are been will would could should
about into over after before than then them they their there here what when where which while who whom whose your you
our out not but its it's his her she him he can may might must just more most some such only own same too very also
say says said new give get got make made always again begin even every many much ever still really""".split())

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MIN_WORDS, MAX_WORDS = 20, 60          # the same length filter as client.py
MAX_NEW_TOKENS = 90                    # as client.py


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.path.expanduser("~/kt/split_noniid"))
    ap.add_argument("--csv", nargs="+", default=None, help="default <data_dir>/client{0..4}/client{i}.csv")
    ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default=os.path.expanduser("~/kt/gen_ft"))
    ap.add_argument("--per_class", type=int, default=1000, help="max training texts per class (balances the data)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation steps")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--p_unguided", type=float, default=0.05, help="share of prompts without keywords")
    ap.add_argument("--clf", default=None,
                    help="classifier folder for the label check, default <data_dir>/server_model/best (if present)")
    ap.add_argument("--eval_n", type=int, default=300, help="held-out prompts used before and after training")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_every", type=int, default=400, help="micro-batches between two checkpoints in <out>")
    ap.add_argument("--adapter_only", action="store_true",
                    help="keep only lora.pt, do not write the merged ~6 GB model (e.g. on Colab / Google Drive)")
    ap.add_argument("--merge_only", default=None,
                    help="path of a lora.pt: merge it into --base, save to --out and exit (no training, no GPU)")
    return ap.parse_args()


# ───────────────────────── data ─────────────────────────
def load_clients(args) -> pd.DataFrame:
    paths = args.csv
    if not paths:
        paths = []
        for i in range(5):
            p = os.path.join(args.data_dir, f"client{i}", f"client{i}.csv")
            paths.append(p if os.path.isfile(p) else os.path.join(args.data_dir, f"client{i}.csv"))
    df = pd.concat([pd.read_csv(p).dropna(subset=["text", "label"]) for p in paths], ignore_index=True)
    df["text"] = df.text.astype(str).map(lambda t: " ".join(t.split()))
    return df.drop_duplicates(subset=["text"]).reset_index(drop=True)


def words_of(text: str):
    """Words and punctuation marks, close to the DistilBERT word split used by the server."""
    return re.findall(r"\w+|[^\w\s]", text)[:58]          # the server truncates at 64 tokens


def candidates(text: str):
    """word -> word index of its first occurrence, filtered like server.gradcam_words."""
    out = {}
    for i, w in enumerate(words_of(text)):
        w = w.lower()
        if w.isalpha() and len(w) >= 3 and w not in STOP and w not in out:
            out[w] = i
    return out


class Keywords:
    """Samples class-typical words of a text (log-odds of the word in its class vs. in all data)."""

    def __init__(self, df: pd.DataFrame):
        self.by_cls = collections.defaultdict(collections.Counter)
        for t, c in zip(df.text, df.label):
            self.by_cls[c].update(candidates(t).keys())
        self.all = collections.Counter()
        for c in self.by_cls.values():
            self.all.update(c)
        self.n_cls = {c: sum(v.values()) for c, v in self.by_cls.items()}
        self.n_all, self.v = sum(self.all.values()), len(self.all)

    def score(self, w, c):
        return (math.log((self.by_cls[c][w] + 0.5) / (self.n_cls[c] + 0.5 * self.v))
                - math.log((self.all[w] + 0.5) / (self.n_all + 0.5 * self.v)))

    def feedback(self, text: str, label: str, rng: random.Random):
        cand = candidates(text)
        if not cand:
            return None
        k = min(len(cand), rng.choice((2, 3, 4, 4, 4)))
        # weighted sampling without replacement (Gumbel top-k): mostly typical words, with some variety
        keys = {w: self.score(w, label) - math.log(-math.log(rng.random() + 1e-12)) for w in cand}
        picked = sorted(keys, key=keys.get, reverse=True)[:k]
        n = len(words_of(text))
        toks = [{"word": norm_word(w), "index": cand[w],
                 "position": "beginning" if cand[w] < n / 3 else ("middle" if cand[w] < 2 * n / 3 else "end")}
                for w in picked]
        return {"label_name": label, "tokens": toks}


def make_examples(df, kw, args, rng):
    """Balanced (prompt, target, label, keywords) tuples."""
    ex = []
    n_words = df.text.str.split().str.len()
    for label, g in df[(n_words >= MIN_WORDS) & (n_words <= MAX_WORDS)].groupby("label"):
        texts = g.text.tolist()
        rng.shuffle(texts)
        for t in texts[:args.per_class]:
            fb = None if rng.random() < args.p_unguided else kw.feedback(t, label, rng)
            prompt = build_prompt(fb) if fb else build_prompt(None, label)
            ex.append((prompt, t, label, [x["word"] for x in fb["tokens"]] if fb else []))
    rng.shuffle(ex)
    return ex


def chat(tok, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


def tokenize(tok, ex, max_len):
    end = "<end_of_turn>" if "<end_of_turn>" in tok.get_vocab() else tok.eos_token
    out = []
    for prompt, text, _, _ in ex:
        p = tok(chat(tok, prompt), add_special_tokens=False).input_ids
        a = tok(text + end, add_special_tokens=False).input_ids
        if len(p) + len(a) <= max_len:
            out.append((p + a, [-100] * len(p) + a))       # the loss is computed on the answer only
    return out


def collate(rows, pad_id, device):
    L = max(len(r[0]) for r in rows)
    ids = torch.tensor([r[0] + [pad_id] * (L - len(r[0])) for r in rows], device=device)
    lab = torch.tensor([r[1] + [-100] * (L - len(r[1])) for r in rows], device=device)
    mask = torch.tensor([[1] * len(r[0]) + [0] * (L - len(r[0])) for r in rows], device=device)
    return ids, mask, lab


def answer_loss(model, ids, mask, lab):
    """Cross entropy on the answer tokens only. Logits are never built for the prompt and the padding:
    batch x length x 152k vocabulary does not fit on an 11 GB card."""
    hidden = model.base_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1]
    target = lab[:, 1:]
    keep = target != -100
    logits = model.get_output_embeddings()(hidden[keep])      # (answer tokens, vocabulary)
    return F.cross_entropy(logits.float(), target[keep])


# ───────────────────────── LoRA ─────────────────────────
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int):
        super().__init__()
        self.base, self.scale = base, 2.0                   # alpha = 2 * rank
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        d = F.linear(F.linear(F.dropout(x, 0.05, self.training).float(), self.A), self.B) * self.scale
        return y + d.to(y.dtype)

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        w = self.base.weight
        w.copy_((w.float() + (self.B @ self.A) * self.scale).to(w.dtype))
        return self.base


def swap(model, fn):
    """Replace every module for which fn returns a new module."""
    for name, mod in list(model.named_modules()):
        new = fn(name.rsplit(".", 1)[-1], mod)
        if new is not None:
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, new)


def add_lora(model, rank):
    swap(model, lambda n, m: LoRALinear(m, rank) if n in LORA_TARGETS and isinstance(m, nn.Linear) else None)
    assert any(p.requires_grad for p in model.parameters()), "no LoRA target layers found in this model"


def lora_state(model):
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}


def load_lora(model, state):
    missing = set(lora_state(model)) - set(state)
    assert not missing and len(state) == len(lora_state(model)), "lora.pt does not match this base model / rank"
    model.load_state_dict(state, strict=False)


def merge_lora(model):
    swap(model, lambda n, m: m.merged() if isinstance(m, LoRALinear) else None)


def safe_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)                  # an interrupted save never destroys the old checkpoint


def merge_only(args):
    saved = torch.load(args.merge_only, map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(os.path.expanduser(args.base), torch_dtype=torch.float16)
    model.requires_grad_(False)
    add_lora(model, saved["rank"])
    load_lora(model, saved["state"])
    merge_lora(model)
    model.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(os.path.expanduser(args.base)).save_pretrained(args.out)
    print(f"[Done] merged model saved to {args.out}")


# ───────────────────────── evaluation ─────────────────────────
@torch.no_grad()
def evaluate(model, tok, ex, clf, device, amp, title):
    """Same generation settings and checks as client.py, on held-out keyword prompts."""
    model.eval()
    model.config.use_cache = True
    tok.padding_side = "left"
    torch.manual_seed(0)
    outs = []
    for i in range(0, len(ex), 16):
        enc = tok([chat(tok, e[0]) for e in ex[i:i + 16]], return_tensors="pt", padding=True,
                  add_special_tokens=False,
                  return_token_type_ids=False).to(device)
        with amp():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=0.8,
                                 top_p=0.9, pad_token_id=tok.pad_token_id)
        outs += [clean_generation(tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)) for g in gen]
    n = len(ex)
    len_ok = [MIN_WORDS <= len(o.split()) <= MAX_WORDS for o in outs]
    kw_ok = [all(contains_all_words(o, [w]) for w in e[3]) for o, e in zip(outs, ex)]
    res = {"length_ok": sum(len_ok) / n, "all_keywords": sum(kw_ok) / n,
           "unique": len(set(outs)) / n, "both_ok": sum(a and b for a, b in zip(len_ok, kw_ok)) / n}
    if clf:
        ctok, cm = clf
        hit1 = hit3 = 0
        for i in range(0, n, 64):
            enc = ctok([o or " " for o in outs[i:i + 64]], truncation=True, padding=True, max_length=64, return_tensors="pt",
                       return_token_type_ids=False).to(device)
            top = cm(**enc).logits.topk(3, dim=1).indices.tolist()
            for t, e in zip(top, ex[i:i + 64]):
                names = [cm.config.id2label[j] for j in t]
                hit1 += names[0] == e[2]
                hit3 += e[2] in names
        res.update(label_top1=hit1 / n, label_top3=hit3 / n)
    print(f"[Eval {title}] " + " | ".join(f"{k}={v:.3f}" for k, v in res.items()))
    for e, o in list(zip(ex, outs))[:3]:
        print(f"    ({e[2]}; {e[3]}) -> {o}")
    model.config.use_cache = False
    return res, outs


def main():
    args = parse_args()
    if args.merge_only:
        merge_only(args)
        return
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    os.makedirs(args.out, exist_ok=True)

    df = load_clients(args)
    df.to_csv(os.path.join(args.out, "merged_clients.csv"), index=False)
    print(f"[Data] merged {len(df)} unique texts, {df.label.nunique()} classes")

    # hold out the evaluation texts BEFORE building keyword statistics and training pairs
    n_words = df.text.str.split().str.len()
    pool = df[(n_words >= MIN_WORDS) & (n_words <= MAX_WORDS)]
    held = pool.sample(n=min(args.eval_n, len(pool) // 10), random_state=args.seed)
    train_df = df.drop(held.index)
    kw = Keywords(train_df)
    eval_ex = []
    for t, c in zip(held.text, held.label):
        fb = kw.feedback(t, c, rng)
        if fb:
            eval_ex.append((build_prompt(fb), t, c, [x["word"] for x in fb["tokens"]]))
    train_ex = make_examples(train_df, kw, args, rng)

    tok = AutoTokenizer.from_pretrained(os.path.expanduser(args.base))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = tokenize(tok, train_ex, args.max_len)
    print(f"[Data] {len(rows)} training pairs, {len(eval_ex)} held-out prompts")
    assert rows, "no training pairs: check --max_len"
    print("[Data] example prompt:\n" + train_ex[0][0] + "\n[Data] example answer:\n" + train_ex[0][1])

    dtype = torch.float16 if cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(os.path.expanduser(args.base), torch_dtype=dtype).to(device)
    model.requires_grad_(False)

    def amp():
        return torch.autocast("cuda", dtype=torch.float16) if cuda else contextlib.nullcontext()

    clf = None
    clf_dir = args.clf or os.path.join(args.data_dir, "server_model", "best")
    if os.path.isdir(clf_dir):
        from transformers import AutoModelForSequenceClassification
        clf = (AutoTokenizer.from_pretrained(clf_dir),
               AutoModelForSequenceClassification.from_pretrained(clf_dir).to(device).eval())
    else:
        print(f"[Eval] no classifier at {clf_dir}: the label check is skipped")

    base_file = os.path.join(args.out, "base_eval.json")
    if os.path.isfile(base_file):
        with open(base_file, encoding="utf-8") as f:
            before, out_before = json.load(f)
        print(f"[Eval base model] restored from {base_file}: {before}")
    else:
        before, out_before = evaluate(model, tok, eval_ex, clf, device, amp, "base model")
        with open(base_file, "w", encoding="utf-8") as f:
            json.dump([before, out_before], f)

    add_lora(model, args.rank)
    params = [p for p in model.parameters() if p.requires_grad]
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps_ep = math.ceil(len(rows) / args.batch)
    total = max(1, math.ceil(steps_ep / args.accum) * args.epochs)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.05, (total - s) / max(1, total - warm)))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    except AttributeError:                                   # older torch
        scaler = torch.cuda.amp.GradScaler(enabled=cuda)

    # resume: the checkpoint is only valid for the same data and training settings
    ck_file = os.path.join(args.out, "checkpoint.pt")
    setup = [len(rows), args.batch, args.accum, args.epochs, args.lr, args.rank, args.seed, args.base]
    done = 0                                                 # micro-batches already trained
    if os.path.isfile(ck_file):
        ck = torch.load(ck_file, map_location="cpu")
        assert ck["setup"] == setup, f"{ck_file} was made with other data/settings: use a new --out"
        load_lora(model, ck["state"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        done = ck["done"]
        print(f"[Train] resumed from {ck_file} at step {done}/{steps_ep * args.epochs}")

    t0, start = time.time(), done
    for ep in range(done // steps_ep, args.epochs):
        model.train()
        order = list(range(len(rows)))
        random.Random(args.seed + ep).shuffle(order)         # same order again after a restart
        run, seen = 0.0, 0
        for step in range(done - ep * steps_ep, steps_ep):
            batch = [rows[i] for i in order[step * args.batch:(step + 1) * args.batch]]
            ids, mask, lab = collate(batch, tok.pad_token_id, device)
            with amp():
                loss = answer_loss(model, ids, mask, lab)
            scaler.scale(loss / args.accum).backward()
            run += loss.item(); seen += 1; done += 1
            boundary = (step + 1) % args.accum == 0 or step + 1 == steps_ep
            if boundary:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scale = scaler.get_scale()
                scaler.step(opt); scaler.update()
                if scaler.get_scale() >= scale:             # the step was not skipped because of an overflow
                    sched.step()
                opt.zero_grad(set_to_none=True)
            if done % 100 == 0 or step + 1 == steps_ep:
                eta = (time.time() - t0) / (done - start) * (args.epochs * steps_ep - done) / 60
                print(f"[Train] epoch {ep + 1}/{args.epochs} step {step + 1}/{steps_ep} "
                      f"loss {run / seen:.4f} ETA {eta:.0f} min", flush=True)
                run, seen = 0.0, 0
            # save only right after an optimizer step, so that no accumulated gradient is lost
            if boundary and (done // args.save_every > (done - args.accum) // args.save_every or step + 1 == steps_ep):
                safe_save({"setup": setup, "done": done, "state": lora_state(model), "opt": opt.state_dict(),
                           "sched": sched.state_dict(), "scaler": scaler.state_dict()}, ck_file)
                safe_save({"rank": args.rank, "state": lora_state(model)}, os.path.join(args.out, "lora.pt"))

    model.gradient_checkpointing_disable()
    merge_lora(model)
    after, out_after = evaluate(model, tok, eval_ex, clf, device, amp, "fine-tuned")

    if not args.adapter_only:
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "eval.json"), "w", encoding="utf-8") as f:
        json.dump({"base": before, "fine_tuned": after, "args": vars(args)}, f, indent=2)
    pd.DataFrame({"label": [e[2] for e in eval_ex], "keywords": [" ".join(e[3]) for e in eval_ex],
                  "real": [e[1] for e in eval_ex], "base_output": out_before,
                  "ft_output": out_after}).to_csv(os.path.join(args.out, "eval_samples.csv"), index=False)
    if args.adapter_only:
        print(f"[Done] adapter saved to {args.out}/lora.pt\n"
              f"       merge on the server:  python3 finetune_gen.py --merge_only lora.pt --out ~/kt/gen_ft")
    else:
        print(f"[Done] merged model saved to {args.out}\n       use it:  python3 client.py --gen_model {args.out} ...")


if __name__ == "__main__":
    main()