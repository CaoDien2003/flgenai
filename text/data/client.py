import os, sys
try:                                           # flush every line, also when stdout is redirected (nohup > log)
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

# (1) old flwr + new protobuf: pure-Python parser (set BEFORE importing flwr)
try:
    import google.protobuf as _pb
    _v = tuple(int(x) for x in _pb.__version__.split(".")[:2])
    if _v > (3, 20):
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
except Exception:
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

# (2) privately installed libraries (nothing in the shared environment is touched); appended => server packages win
_PRIV = os.path.expanduser("~/kt/pylibs")
if os.path.isdir(_PRIV) and _PRIV not in sys.path:
    sys.path.append(_PRIV)
os.environ.setdefault("HF_HOME", os.path.expanduser("~/kt/hf_cache"))
os.environ.setdefault("USE_TF", "0")

import argparse, contextlib, gc, glob, inspect, json, pathlib, random, socket, threading, time, traceback
from typing import Dict, List

import flwr as fl
import grpc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DistilBertForSequenceClassification
from huggingface_hub import login

# Fix "fit_round received 0 results and N failures" (flwr 0.19 cannot serialise a non-empty config with
# protobuf >= 4.x, the failure happens on the server and the clients just wait forever).
import flwr_compat
print("[Init]", flwr_compat.apply())

from text_common import (MODEL_ID, LABEL2ID as TC_LABEL2ID, build_prompt, clean_generation,
                         contains_all_words, dedup_key, norm_word)

# ── Fix "the 2nd client is closed by the server right away (StopIteration)" ─────────────────────
# flwr 0.19 uses the peer address (ip:port) of the TCP connection as the client id (cid). By default gRPC SHARES
# one TCP connection between all channels to the same address inside one process => two clients get the SAME cid
# => the server rejects the second one. A private subchannel pool per channel => one TCP connection per client.
_orig_insecure_channel = grpc.insecure_channel
def _insecure_channel_local_pool(target, options=None, *args, **kwargs):
    opts = list(options or []) + [("grpc.use_local_subchannel_pool", 1)]
    return _orig_insecure_channel(target, opts, *args, **kwargs)
grpc.insecure_channel = _insecure_channel_local_pool

# ───────────────────────── ARGUMENTS ─────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument("--n_clients", type=int, default=5)
ap.add_argument("--ids", nargs="+", default=None, help="default c0..c{n-1}")
ap.add_argument("--csv", nargs="+", default=None, help="default <data_dir>/client{i}/client{i}.csv")
ap.add_argument("--data_dir", default=os.path.expanduser("~/kt/split_noniid"))
ap.add_argument("--server", default="127.0.0.1:8080", help="same machine as the server -> 127.0.0.1:8080")
ap.add_argument("--root", default=os.path.expanduser("~/kt/split_noniid"))
ap.add_argument("--label_map", default=None, help="default <root>/label2id.json (the file the server uses)")
ap.add_argument("--base_model", default="distilbert-base-uncased")
ap.add_argument("--gen_model", default=MODEL_ID, help="google/gemma-2b-it or a merged fine-tuned Gemma folder")
ap.add_argument("--parallel_train", type=int, default=0,
                help="clients trained at the same time on the GPU; 0 = min(n_clients, 2) (default). "
                     "Raise it if nvidia-smi shows spare VRAM, use 1 to train one after another. "
                     "Generation is always exclusive.")
ap.add_argument("--pred_match", choices=["strict", "topk", "off"], default="topk",
                help="strict (paper): keep a generated text only if the model's argmax is the wanted label; "
                     "topk (default): the wanted label must be in the model's top --pred_topk labels; "
                     "off: skip that check. The check runs with W_g, which by construction gets the feedback classes "
                     "WRONG (HEALTHY LIVING -> WELLNESS 1/3 of the time), so 'strict' throws away exactly the "
                     "texts that would teach the model something and keeps only the ones it already knows")
ap.add_argument("--pred_topk", type=int, default=3)
ap.add_argument("--syn_ratio", type=float, default=0.10,
                help="oversample D_g so it makes up about this share of an epoch (capped by --syn_max_repeat). "
                     "Without it ~40 synthetic texts per class sit next to ~50-70k real ones (<0.5%%) and have no "
                     "measurable effect on training. 0 = no oversampling (paper)")
ap.add_argument("--syn_max_repeat", type=int, default=10)
ap.add_argument("--no_datagen", action="store_true",
                help="plain FedAvg baseline: never load Gemma, never generate data")
ap.add_argument("--unguided", action="store_true", help="ablation: DataGen WITHOUT feedback")
ap.add_argument("--local_epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--max_steps", type=int, default=0,
                help="local training steps (batches of 32) per round; 0 = --local_epochs full passes over D_aug. "
                     "e.g. 400 = ~13k samples per client per round")
ap.add_argument("--amp", choices=["auto", "on", "off"], default="auto",
                help="fp16 autocast for the classifier. auto = only on GPUs with tensor cores (compute capability "
                     ">= 7.0); on a GTX 1080 Ti (6.1) fp32 trains ~25%% faster than fp16")
ap.add_argument("--n_per_class", type=int, default=40,
                help="Algorithm 2 'N': synthetic samples wanted per feedback class and trigger")
ap.add_argument("--target_per_heat", type=int, default=3,
                help="accepted samples kept per feedback item per pass (1 dropped valid texts: e.g. class IMPACT "
                     "had 24 texts that passed every check but only 6 were kept, target 40)")
ap.add_argument("--max_passes", type=int, default=3, help="passes over the feedback items while |D_g| < N")
ap.add_argument("--max_tries", type=int, default=10, help="sampled generations per feedback item and pass")
ap.add_argument("--heats_per_batch", type=int, default=4, help="feedback items generated together in one GPU batch")
ap.add_argument("--late_after", type=int, default=0,
                help="drift control: from this GLOBAL round on use --lr_late and --steps_late (0 = off). "
                     "Fast learning first (e.g. lr 2e-5, 400 steps), then smaller local updates so the clients do "
                     "not pull W_g back to their own label distribution")
ap.add_argument("--lr_late", type=float, default=1e-5)
ap.add_argument("--steps_late", type=int, default=200)
ap.add_argument("--gen_dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                help="dtype of the generator on the GPU (auto = bf16 if torch says it is supported, else fp16)")
ARGS = ap.parse_args()

IDS  = ARGS.ids or [f"c{i}" for i in range(ARGS.n_clients)]
def _default_csv(i: int) -> str:
    d = os.path.join(ARGS.data_dir, f"client{i}")
    for p in (os.path.join(d, f"client{i}.csv"), os.path.join(ARGS.data_dir, f"client{i}.csv")):
        if os.path.isfile(p):
            return p
    return os.path.join(d, f"client{i}.csv")          # not found -> clear error when the CSV is read

CSVS = [os.path.expanduser(p) for p in (ARGS.csv or [_default_csv(i) for i in range(len(IDS))])]
assert len(IDS) == len(CSVS), "--ids and --csv must have the same number of items"

ROOT           = ARGS.root
SERVER_ADDRESS = ARGS.server
LABEL_MAP_PATH = ARGS.label_map or f"{ROOT}/label2id.json"
BASE_MODEL     = ARGS.base_model
USE_GRADCAM_FEEDBACK = not ARGS.unguided
DATAGEN        = not ARGS.no_datagen

REQUIRE_PRED_MATCH = ARGS.pred_match != "off"      # paper: keep only text whose predicted label equals the wanted label
PRED_TOPK      = 1 if ARGS.pred_match == "strict" else max(1, ARGS.pred_topk)
SYN_RATIO      = max(0.0, ARGS.syn_ratio)
SYN_MAX_REPEAT = max(1, ARGS.syn_max_repeat)
REQUIRE_ALL_TOKENS = True       # paper: generated text must contain ALL important tokens
MAX_LEN        = 64
LOCAL_EPOCHS   = ARGS.local_epochs
BATCH_SIZE     = 32
LR             = ARGS.lr
MIN_WORDS      = 20             # the prompt of G asks for 20-40 words
MAX_WORDS      = 60
MAX_NEW_TOKENS = 90
N_PER_CLASS    = ARGS.n_per_class
TARGET_PER_HEAT = ARGS.target_per_heat
MAX_PASSES     = ARGS.max_passes
MAX_TRIES      = ARGS.max_tries
HEATS_PER_BATCH = max(1, ARGS.heats_per_batch)
UNGUIDED_N     = 60             # samples per trigger in the unguided baseline (no feedback => no classes)
KEEP_CKPTS     = 2              # checkpoints kept per client

os.makedirs(ROOT, exist_ok=True)
if os.environ.get("HF_TOKEN"):
    _tok = os.environ["HF_TOKEN"].strip().strip("'\"")
    os.environ["HF_TOKEN"] = _tok
    if _tok.count("hf_") > 1 or " " in _tok:
        raise SystemExit("[Init] HF_TOKEN looks like TWO tokens pasted together (it contains 'hf_' more than once or a "
                         "space). Run:  unset HF_TOKEN ; export HF_TOKEN=<one single token>")
    try:
        login(_tok)
    except Exception as _e:
        raise SystemExit(f"[Init] Hugging Face rejected HF_TOKEN ({type(_e).__name__}). Create a new READ token at "
                         f"https://huggingface.co/settings/tokens, then:  unset HF_TOKEN ; export HF_TOKEN=hf_xxx\n"
                         f"  (or use --gen_model <local folder> / --no_datagen)")

device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_cuda = device.type == "cuda"
if ARGS.amp == "auto":
    USE_AMP = use_cuda and torch.cuda.get_device_capability()[0] >= 7
else:
    USE_AMP = use_cuda and ARGS.amp == "on"
MAX_STEPS = ARGS.max_steps
print(f"[Init] device={device} server={SERVER_ADDRESS} clients={IDS} gen_model={ARGS.gen_model} "
      f"mode={'FedAvg only (no datagen)' if ARGS.no_datagen else ('guided (feedback)' if USE_GRADCAM_FEEDBACK else 'unguided')} "
      f"parallel_train={ARGS.parallel_train or min(len(IDS), 2)} amp={USE_AMP} max_steps={MAX_STEPS or 'off'} "
      f"lr={ARGS.lr}" + (f" -> from round {ARGS.late_after}: lr={ARGS.lr_late} steps={ARGS.steps_late}"
                          if ARGS.late_after > 0 else ""))

# ───────────────────────── LABELS ─────────────────────────
with open(LABEL_MAP_PATH, encoding="utf-8") as f:
    label2id: Dict[str, int] = json.load(f)
NUM_LABELS  = len(label2id)
LABEL_NAMES = {v: k for k, v in label2id.items()}
if label2id != TC_LABEL2ID:          # a mismatch would silently corrupt label ids, so stop here
    raise SystemExit(f"[Init] {LABEL_MAP_PATH} ({NUM_LABELS} labels) differs from text_common.LABELS "
                     f"({len(TC_LABEL2ID)} labels). Use the same label table everywhere.")

# ───────────────────────── GPU coordination ─────────────────────────
class GpuGate:
    """Training: at most max_train clients at once. Generation (Gemma): exclusive and preferred over training."""
    def __init__(self, max_train: int):
        self.cv, self.max_train = threading.Condition(), max(1, max_train)
        self.n_train, self.gen, self.gen_waiting = 0, False, 0

    @contextlib.contextmanager
    def train(self):
        with self.cv:
            while self.gen or self.gen_waiting or self.n_train >= self.max_train:
                self.cv.wait()
            self.n_train += 1
        try:
            yield
        finally:
            with self.cv:
                self.n_train -= 1
                self.cv.notify_all()

    @contextlib.contextmanager
    def generate(self):
        with self.cv:
            self.gen_waiting += 1
            while self.gen or self.n_train > 0:
                self.cv.wait()
            self.gen_waiting -= 1
            self.gen = True
        try:
            yield
        finally:
            with self.cv:
                self.gen = False
                self.cv.notify_all()

GATE = GpuGate(ARGS.parallel_train or min(len(IDS), 2))

# ───────────────────────── Shared Gemma ─────────────────────────
_GEMMA = {}
def get_gemma():
    if not _GEMMA:
        src = os.path.expanduser(ARGS.gen_model)
        tok = AutoTokenizer.from_pretrained(src)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if use_cuda and ARGS.gen_dtype != "auto":
            dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[ARGS.gen_dtype]
        elif use_cuda:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        try:
            mdl = AutoModelForCausalLM.from_pretrained(src, torch_dtype=dtype, low_cpu_mem_usage=True)
        except ImportError:                      # accelerate missing -> plain load
            mdl = AutoModelForCausalLM.from_pretrained(src, torch_dtype=dtype)
        mdl.eval()                               # stays on the CPU until gemma_on_gpu()
        _GEMMA.update(tok=tok, mdl=mdl)
    return _GEMMA["tok"], _GEMMA["mdl"]

@contextlib.contextmanager
def gemma_on_gpu():
    tok, mdl = get_gemma()
    if use_cuda:
        gc.collect(); torch.cuda.empty_cache()
        mdl.to("cuda")
    try:
        yield
    finally:
        if use_cuda:
            mdl.to("cpu")
            gc.collect(); torch.cuda.empty_cache()

@torch.no_grad()
def gemma_generate(prompts: List[str], bs: int = 10) -> List[str]:
    tok, mdl = get_gemma()
    outs = []
    for i in range(0, len(prompts), bs):
        chats = [tok.apply_chat_template([{"role": "user", "content": p}],
                                         tokenize=False, add_generation_prompt=True)
                 for p in prompts[i:i + bs]]
        enc = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to(mdl.device)
        gen = mdl.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                           temperature=0.8, top_p=0.9, pad_token_id=tok.pad_token_id)
        for g in gen:
            outs.append(clean_generation(tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)))
    return outs

def preflight_generator() -> None:
    """Load the generator (on the CPU) once at start-up so an access problem is reported immediately."""
    src = os.path.expanduser(ARGS.gen_model)
    print(f"[Init] loading generator {src} (first run downloads ~5GB into {os.environ.get('HF_HOME')}) ...")
    try:
        get_gemma()
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        hint = ""
        if "gated" in msg.lower() or "401" in msg or "restricted" in msg.lower():
            hint = ("\n  -> google/gemma-2b-it is a GATED model:\n"
                    "     1. open https://huggingface.co/google/gemma-2b-it while logged in and accept the licence\n"
                    "     2. create a READ token at https://huggingface.co/settings/tokens\n"
                    "     3. in the SAME shell run:  export HF_TOKEN=hf_xxx   and start client.py again\n"
                    "     (or use --gen_model <folder of a fine-tuned/merged Gemma>, or --no_datagen for plain FedAvg)")
        raise SystemExit(f"[Init] cannot load the generator.{hint}\n  {msg[:400]}")
    print("[Init] generator loaded (kept on the CPU until a feedback round)")

def to_fb(heat, cls: int) -> dict:
    """Convert the server feedback ([word, position, score, word_index]) to the dict text_common.build_prompt expects."""
    toks = []
    for i, h in enumerate(heat):
        toks.append({"word": norm_word(h[0]), "position": h[1],
                     "index": h[3] if len(h) > 3 else i})     # word_index is sent by the server; fall back to the order
    return {"label_name": LABEL_NAMES[cls], "tokens": toks}

def _dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# ───────────────────────── Classifier ─────────────────────────
class DistilBertClassifier(nn.Module):          # MUST be identical to the server (same parameter names)
    def __init__(self, num_labels):
        super().__init__()
        self.model = DistilBertForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=num_labels)

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

def encode(tokenizer, texts: List[str]):
    enc = tokenizer(texts, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]

class EncodedDataset(Dataset):
    def __init__(self, ids, mask, labels):
        self.ids, self.mask = ids, mask
        self.y = torch.tensor(labels, dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.mask[i], "labels": self.y[i]}

# ───────────────────────── Client ─────────────────────────
class NewsClient(fl.client.NumPyClient):
    def __init__(self, cid: str, csv_path: str):
        super().__init__()
        self.cid        = cid
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"[{cid}] data file not found: {csv_path}")
        self.base       = os.path.dirname(os.path.abspath(csv_path))   # every output lives next to the client's CSV
        self.ckpt_dir   = f"{self.base}/client_ckpt_{cid}"
        self.fb_root    = f"{self.base}/datagen_feedback_{cid}"        # guided runs
        self.local_root = f"{self.base}/datagen_local_{cid}"           # unguided runs
        os.makedirs(self.ckpt_dir, exist_ok=True)

        df = pd.read_csv(csv_path).dropna(subset=["text", "label"])
        df["y"] = df.label.map(label2id)
        assert df["y"].notna().all(), f"[{cid}] CSV has labels that are not in label2id.json"
        self.real_texts : List[str] = df.text.astype(str).tolist()
        self.real_labels: List[int] = df.y.astype(int).tolist()
        self.syn_texts, self.syn_labels, self.syn_seen = [], [], set()   # D_g
        self.status = "initialised, not connected yet"                   # printed by [Heartbeat]

        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
        self.model     = DistilBertClassifier(NUM_LABELS).to(device)
        # tokenise the real data ONCE (it never changes), only the synthetic part is re-encoded each round
        self.real_ids, self.real_mask = encode(self.tokenizer, self.real_texts)
        self.last_round_done = self._load_ckpt()
        self.offset    = max(0, self.last_round_done)
        self._load_past_synthetic()
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
        except Exception:
            self.scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
        print(f"[Client {cid}] real={len(self.real_texts)} synthetic(restored)={len(self.syn_texts)}")

    def _ckpt_path(self, r): return os.path.join(self.ckpt_dir, f"round_{r}.pt")

    def _load_ckpt(self) -> int:
        files = glob.glob(os.path.join(self.ckpt_dir, "round_*.pt"))
        if not files:
            return -1
        files.sort(key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]))
        ck = torch.load(files[-1], map_location="cpu")
        self.model.load_state_dict(ck["model"])
        print(f"[Client {self.cid}] resumed from {files[-1]}")
        return ck["round"]

    def _save_ckpt(self, r):
        torch.save({"round": r, "model": self.model.state_dict()}, self._ckpt_path(r))
        # a checkpoint is ~260MB: keep only the newest KEEP_CKPTS so the disk does not fill up
        files = sorted(glob.glob(os.path.join(self.ckpt_dir, "round_*.pt")),
                       key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]))
        for old in files[:-KEEP_CKPTS]:
            try:
                os.remove(old)
            except OSError:
                pass

    def _add_syn(self, text: str, cls: int):
        self.syn_texts.append(text); self.syn_labels.append(cls); self.syn_seen.add(dedup_key(text))

    def _load_past_synthetic(self):
        # Only the folder of the CURRENT mode is restored, so guided and unguided runs never mix their data.
        root = self.fb_root if USE_GRADCAM_FEEDBACK else self.local_root
        for j in sorted(pathlib.Path(root).glob("round_*/class_*/headlines.json")):
            cls = int(j.parent.name.split("_")[1])
            with open(j, encoding="utf-8") as f:
                for t in json.load(f):
                    if t and dedup_key(t) not in self.syn_seen:
                        self._add_syn(t, cls)

    @torch.no_grad()
    def _predict_labels(self, texts: List[str], k: int = 1) -> List[List[int]]:
        """Top-k predicted labels of every text (k=1 -> the argmax only)."""
        self.model.eval()
        preds = []
        for i in range(0, len(texts), 64):
            enc = self.tokenizer(texts[i:i + 64], truncation=True, padding=True,
                                 max_length=MAX_LEN, return_tensors="pt").to(device)
            with torch.amp.autocast(device_type="cuda", enabled=USE_AMP):
                logits = self.model(enc["input_ids"], attention_mask=enc["attention_mask"]).logits
            preds += logits.float().topk(k, dim=1).indices.tolist()
        return preds

    def _label_ok(self, pred_topk: List[int], cls: int) -> bool:
        return (not REQUIRE_PRED_MATCH) or cls in pred_topk[:PRED_TOPK]

    def _text_ok(self, text: str, words: List[str]) -> bool:
        n = len(text.split())
        if n < MIN_WORDS or n > MAX_WORDS or dedup_key(text) in self.syn_seen:
            return False
        if words:
            hit  = sum(contains_all_words(text, [w]) for w in words)
            need = len(words) if REQUIRE_ALL_TOKENS else max(1, len(words) // 2)
            if hit < need:
                return False
        return True

    # ---- Algorithm 2: guided generation ----
    def _generate_guided(self, mis: dict, rnd: int):
        base = os.path.join(self.fb_root, f"round_{rnd}")
        for cls_s, lst in mis.items():
            cls, gen = int(cls_s), []
            _dump(os.path.join(base, f"class_{cls}", "heatmaps.json"), lst)
            items = [to_fb(it["heatmap"], cls) for it in lst if it.get("heatmap")]
            passes = 0
            st = {"generated": 0, "text_ok": 0, "label_ok": 0}
            while items and len(gen) < N_PER_CLASS and passes < MAX_PASSES:        # Algorithm 2, line 3
                passes += 1
                for s in range(0, len(items), HEATS_PER_BATCH):                     # line 4: every feedback item
                    if len(gen) >= N_PER_CLASS:
                        break
                    chunk   = items[s:s + HEATS_PER_BATCH]
                    prompts = [build_prompt(fb) for fb in chunk for _ in range(MAX_TRIES)]   # lines 5-6
                    outs    = gemma_generate(prompts, bs=len(prompts))                       # line 7
                    for j, fb in enumerate(chunk):
                        words = [t["word"] for t in fb["tokens"]]
                        mine  = outs[j * MAX_TRIES:(j + 1) * MAX_TRIES]
                        cands = list(dict.fromkeys(o for o in mine if self._text_ok(o, words)))
                        st["generated"] += len(mine); st["text_ok"] += len(cands)
                        if not cands:
                            continue
                        preds = self._predict_labels(cands, PRED_TOPK)
                        good  = [c for c, p in zip(cands, preds) if self._label_ok(p, cls)]
                        st["label_ok"] += len(good)
                        kept  = 0
                        for g in good:
                            if kept >= TARGET_PER_HEAT or len(gen) >= N_PER_CLASS:
                                break
                            if dedup_key(g) in self.syn_seen:
                                continue
                            self._add_syn(g, cls); gen.append(g); kept += 1
            print(f"[Client {self.cid}] class {cls} ({LABEL_NAMES[cls]}): kept {len(gen)}/{N_PER_CLASS} | "
                  f"generated {st['generated']}, passed word/length/duplicate checks {st['text_ok']}, "
                  f"predicted as the wanted label {st['label_ok']} | {len(items)} feedback items, {passes} pass(es)")
            _dump(os.path.join(base, f"class_{cls}", "headlines.json"), gen)

    # ---- Baseline: DataGen without feedback ----
    def _generate_unguided(self, n: int, rnd: int):
        classes = random.choices(self.real_labels, k=n)
        outs = gemma_generate([build_prompt(None, LABEL_NAMES[c]) for c in classes], bs=20)
        keep = [(o, c) for o, c in zip(outs, classes) if self._text_ok(o, [])]
        if not keep:
            return
        preds = self._predict_labels([o for o, _ in keep], PRED_TOPK)
        by_cls: Dict[int, List[str]] = {}
        for (o, c), p in zip(keep, preds):
            if self._label_ok(p, c) and dedup_key(o) not in self.syn_seen:
                self._add_syn(o, c); by_cls.setdefault(c, []).append(o)
        for c, lst in by_cls.items():
            _dump(os.path.join(self.local_root, f"round_{rnd}", f"class_{c}", "headlines.json"), lst)

    # ---- Flower API ----
    def get_parameters(self, config=None):
        return [p.detach().cpu().numpy() for p in self.model.state_dict().values()]

    def set_parameters(self, params):
        sd = self.model.state_dict()
        assert len(params) == len(sd)
        for (k, v), p in zip(sd.items(), params):
            sd[k] = torch.tensor(p, dtype=v.dtype)
        self.model.load_state_dict(sd, strict=True)

    def fit(self, parameters, config):
        try:
            return self._fit(parameters, config)
        except Exception:
            self.status = "ERROR inside fit (see traceback)"
            print(f"[Client {self.cid}] ERROR inside fit:")
            traceback.print_exc()
            raise

    def _fit(self, parameters, config):
        rnd = int(config.get("global_round", self.offset + int(config.get("server_round", 1))))
        print(f"[Client {self.cid}] >>> GLOBAL ROUND {rnd}")
        self.status = f"round {rnd}: received parameters from the server"
        self.set_parameters(parameters)                       # W_g from the server

        # ---------- Algorithm 2: data generation (exclusive GPU) ----------
        n_before = len(self.syn_texts)
        t_gen = time.time()
        mis = config.get("misclass_map")
        if mis and config.get("feedback_for", self.cid) != self.cid:
            print(f"[Client {self.cid}] !!! received feedback addressed to {config.get('feedback_for')}: IGNORED")
            mis = None
        if mis:
            print(f"[Client {self.cid}] round {rnd}: received server feedback for classes {sorted(json.loads(mis), key=int)}")
        self.status = f"round {rnd}: " + ("generating data (waiting for the GPU)"
                                          if (mis or config.get("gen_trigger")) else "waiting for the GPU to train")
        try:
            if DATAGEN and USE_GRADCAM_FEEDBACK and mis:
                with GATE.generate(), gemma_on_gpu():
                    self._generate_guided(json.loads(mis), rnd)
            elif DATAGEN and (not USE_GRADCAM_FEEDBACK) and config.get("gen_trigger"):
                with GATE.generate(), gemma_on_gpu():
                    self._generate_unguided(UNGUIDED_N, rnd)
        except Exception:
            # e.g. CUDA out-of-memory or a sampling error: keep the data generated so far and train anyway
            print(f"[Client {self.cid}] !!! DATA GENERATION FAILED in round {rnd}; training continues without "
                  f"the missing synthetic data:")
            traceback.print_exc()
            if use_cuda:
                gc.collect(); torch.cuda.empty_cache()
        t_gen = time.time() - t_gen
        n_new = len(self.syn_texts) - n_before
        if n_new:
            print(f"[Client {self.cid}] +{n_new} synthetic (total {len(self.syn_texts)}) in {t_gen:.0f}s")
            os.makedirs(f"{self.base}/synthetic_data", exist_ok=True)
            # all synthetic data of this client so far (label as a NAME, like the real CSVs)
            pd.DataFrame({"text": self.syn_texts, "label": [LABEL_NAMES[c] for c in self.syn_labels],
                          "label_id": self.syn_labels}).to_csv(
                f"{self.base}/synthetic_data/synthetic_{self.cid}_round{rnd}.csv", index=False)
        t_train = time.time()

        # ---------- Train on D_aug = D_local U D_g ----------
        if self.syn_texts:
            s_ids, s_mask = encode(self.tokenizer, self.syn_texts)
            # oversample D_g: a few hundred synthetic texts next to 50-70k real ones are otherwise invisible
            rep = 1
            if SYN_RATIO > 0:
                rep = int(min(SYN_MAX_REPEAT,
                              max(1, round(SYN_RATIO * len(self.real_labels) / len(self.syn_labels)))))
            ids  = torch.cat([self.real_ids] + [s_ids] * rep)
            mask = torch.cat([self.real_mask] + [s_mask] * rep)
            labels = self.real_labels + self.syn_labels * rep
            print(f"[Client {self.cid}] D_aug = {len(self.real_labels)} real + {len(self.syn_labels)} synthetic x{rep}")
        else:
            ids, mask, labels = self.real_ids, self.real_mask, self.real_labels
        ds = EncodedDataset(ids, mask, labels)
        dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
        loss_fn = nn.CrossEntropyLoss()
        last_loss = 0.0

        late = ARGS.late_after > 0 and rnd >= ARGS.late_after
        LR_R = ARGS.lr_late if late else LR                      # learning rate and local steps of THIS round
        MAX_STEPS = ARGS.steps_late if late else globals()["MAX_STEPS"]
        with GATE.train():
            self.model.train()
            opt = optim.AdamW(self.model.parameters(), lr=LR_R)
            # --max_steps > 0: a fixed number of local steps per round (random batches of D_aug, every client the
            # same amount of work) instead of LOCAL_EPOCHS full passes. Shorter local training = less client drift.
            n_epochs = LOCAL_EPOCHS if MAX_STEPS <= 0 else 10**9
            step, tot_loss, tot_b = 0, 0.0, 0
            for ep in range(n_epochs):
                self.status = (f"round {rnd}: train epoch {ep + 1}/{LOCAL_EPOCHS}" if MAX_STEPS <= 0 else
                               f"round {rnd}: train step {step}/{MAX_STEPS}")
                run_loss, n_b = 0.0, 0
                for b in dl:
                    L = int(b["attention_mask"].sum(1).max())          # dynamic padding: ~1.4x faster, same result
                    x, m, y = (b["input_ids"][:, :L].to(device), b["attention_mask"][:, :L].to(device),
                               b["labels"].to(device))
                    with torch.amp.autocast(device_type="cuda", enabled=USE_AMP):
                        logits = self.model(x, attention_mask=m).logits
                    loss = loss_fn(logits.float(), y)
                    opt.zero_grad()
                    self.scaler.scale(loss).backward()
                    self.scaler.step(opt)
                    self.scaler.update()
                    run_loss += loss.detach(); n_b += 1; step += 1
                    if MAX_STEPS > 0 and step >= MAX_STEPS:
                        break
                tot_loss += float(run_loss); tot_b += n_b
                if MAX_STEPS <= 0:
                    last_loss = float(run_loss) / max(n_b, 1)
                    print(f"[Client {self.cid}] round {rnd} epoch {ep + 1}/{LOCAL_EPOCHS}: loss {last_loss:.4f}")
                elif step >= MAX_STEPS:
                    last_loss = tot_loss / max(tot_b, 1)      # mean over ALL steps of the round (sent to the server)
                    print(f"[Client {self.cid}] round {rnd} {step}/{MAX_STEPS} steps: loss {last_loss:.4f}")
                    break
            self._save_ckpt(rnd)
            params, n = self.get_parameters(), len(self.real_labels) + len(self.syn_labels)   # FedAvg weight: no repeats
            del opt
        del dl, ds
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        self.status = f"finished round {rnd}, waiting for the next round"
        print(f"[Client {self.cid}] finished round {rnd}")
        # train_loss lets the server evaluate trigger condition (2) "clients overfit their local data"
        t_train = time.time() - t_train
        return params, n, {"train_loss": last_loss, "client": self.cid,
                           "gen_time_s": float(t_gen), "train_time_s": float(t_train),
                           "n_real": len(self.real_labels), "n_syn_total": len(self.syn_labels),
                           "n_syn_new": int(n_new), "got_feedback": int(bool(mis))}

    def evaluate(self, parameters, config):
        return 0.0, len(self.real_texts), {}      # the server evaluates by itself (fraction_eval=0)

    def get_properties(self, config=None):
        # Old flwr: if the client does NOT define get_properties, start_numpy_client runs
        # `del NumPyClientWrapper.get_properties` (an attribute of the CLASS). With several clients in several
        # threads the second one deletes it again -> AttributeError. Defining it avoids that.
        return {}

# ───────────────────────── Run ─────────────────────────
def wait_for_server(addr: str, tries: int = 6, delay: int = 5) -> bool:
    host, _, port = addr.rpartition(":")
    for i in range(1, tries + 1):
        try:
            socket.create_connection((host, int(port)), timeout=5).close()
            print(f"[Init] TCP to {addr}: OK")
            return True
        except (OSError, ValueError) as e:
            print(f"[Init] cannot reach {addr} ({e}) - retry {i}/{tries}")
            time.sleep(delay)
    return False

def run_client(client: NewsClient, idx: int = 0):
    try:
        client.status = "connect called - waiting for the server to start a round (it needs all clients)"
        kw = {}
        # extra safety: different channel arguments per client => their connections can never be merged
        if "grpc_max_message_length" in inspect.signature(fl.client.start_numpy_client).parameters:
            kw["grpc_max_message_length"] = 536870912 + idx
        fl.client.start_numpy_client(server_address=SERVER_ADDRESS, client=client, **kw)
        client.status = "disconnected (the server finished)"
    except Exception:
        client.status = "ERROR (see traceback)"
        print(f"[Client {client.cid}] ERROR:")
        traceback.print_exc()

def heartbeat(clients, every: int = 60):
    """Print every client's status once a minute to show the process is alive and what it is doing."""
    while True:
        time.sleep(every)
        print("[Heartbeat] " + " | ".join(f"{c.cid}: {c.status}" for c in clients))

if __name__ == "__main__":
    print("flwr version:", fl.__version__)
    if DATAGEN:
        preflight_generator()
    clients = [NewsClient(cid, path) for cid, path in zip(IDS, CSVS)]   # build all of them before connecting
    if not wait_for_server(SERVER_ADDRESS):
        raise SystemExit(f"Cannot reach {SERVER_ADDRESS}: is server.py running?")
    threads = [threading.Thread(target=run_client, args=(c, i), name=f"client-{c.cid}")
               for i, c in enumerate(clients)]
    for t in threads:
        t.start()
        time.sleep(2)                              # small stagger between client start-ups
    threading.Thread(target=heartbeat, args=(clients,), daemon=True).start()
    for t in threads:
        t.join()