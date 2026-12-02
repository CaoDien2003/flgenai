import os, sys
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

try:
    import google.protobuf as _pb
    _v = tuple(int(x) for x in _pb.__version__.split(".")[:2])
    if _v > (3, 20):
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
except Exception:
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

_PRIV = os.path.expanduser("~/kt/pylibs")
if os.path.isdir(_PRIV) and _PRIV not in sys.path:
    sys.path.append(_PRIV)
os.environ.setdefault("HF_HOME", os.path.expanduser("~/kt/hf_cache"))
os.environ.setdefault("USE_TF", "0")

import argparse, contextlib, gc, glob, inspect, json, pathlib, random, socket, threading, time, traceback
from typing import Dict, List

import flwr as fl
import grpc
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DistilBertForSequenceClassification
from huggingface_hub import login

import flwr_compat
print("[Init]", flwr_compat.apply())

from text_common import (MODEL_ID, LABEL2ID as TC_LABEL2ID, build_prompt, clean_generation,
                         contains_all_words, dedup_key, norm_word)

_orig_insecure_channel = grpc.insecure_channel
def _insecure_channel_local_pool(target, options=None, *args, **kwargs):
    opts = list(options or []) + [("grpc.use_local_subchannel_pool", 1)]
    return _orig_insecure_channel(target, opts, *args, **kwargs)
grpc.insecure_channel = _insecure_channel_local_pool

ap = argparse.ArgumentParser()
ap.add_argument("--n_clients", type=int, default=5)
ap.add_argument("--ids", nargs="+", default=None, help="default c0..c{n-1}")
ap.add_argument("--csv", nargs="+", default=None, help="default <data_dir>/client{i}/client{i}.csv")
ap.add_argument("--data_dir", default=os.path.expanduser("~/kt"))
ap.add_argument("--server", default="127.0.0.1:8080", help="same machine as the server -> 127.0.0.1:8080")
ap.add_argument("--root", default=os.path.expanduser("~/kt"))
ap.add_argument("--label_map", default=None, help="default <root>/label2id.json (the file the server uses)")
ap.add_argument("--base_model", default="distilbert-base-uncased")
ap.add_argument("--gen_model", default=MODEL_ID, help="google/gemma-2b-it or a merged fine-tuned Gemma folder")
ap.add_argument("--parallel_train", type=int, default=0,
                help="clients trained at the same time on the GPU; 0 = min(n_clients, 2) (default). "
                     "Raise it if nvidia-smi shows spare VRAM, use 1 to train one after another. "
                     "Generation is always exclusive.")
ap.add_argument("--pred_match", choices=["strict", "off"], default="strict",
                help="strict (paper): keep a generated text only if the client's model predicts the wanted label; "
                     "off: skip that check (use it when almost nothing passes for the hardest classes)")
ap.add_argument("--no_datagen", action="store_true",
                help="plain FedAvg baseline: never load Gemma, never generate data")
ap.add_argument("--unguided", action="store_true", help="ablation: DataGen WITHOUT feedback")
ap.add_argument("--local_epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--n_per_class", type=int, default=40,
                help="Algorithm 2 'N': synthetic samples wanted per feedback class and trigger")
ap.add_argument("--target_per_heat", type=int, default=1, help="accepted samples kept per feedback item per pass")
ap.add_argument("--max_passes", type=int, default=3, help="passes over the feedback items while |D_g| < N")
ap.add_argument("--max_tries", type=int, default=10, help="sampled generations per feedback item and pass")
ap.add_argument("--heats_per_batch", type=int, default=4, help="feedback items generated together in one GPU batch")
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

REQUIRE_PRED_MATCH = ARGS.pred_match == "strict"
REQUIRE_ALL_TOKENS = True
MAX_LEN        = 64
LOCAL_EPOCHS   = ARGS.local_epochs
BATCH_SIZE     = 32
LR             = ARGS.lr
MIN_WORDS      = 20
MAX_WORDS      = 60
MAX_NEW_TOKENS = 90
N_PER_CLASS    = ARGS.n_per_class
TARGET_PER_HEAT = ARGS.target_per_heat
MAX_PASSES     = ARGS.max_passes
MAX_TRIES      = ARGS.max_tries
HEATS_PER_BATCH = max(1, ARGS.heats_per_batch)
UNGUIDED_N     = 60
KEEP_CKPTS     = 2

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
print(f"[Init] device={device} server={SERVER_ADDRESS} clients={IDS} gen_model={ARGS.gen_model} "
      f"mode={'FedAvg only (no datagen)' if ARGS.no_datagen else ('guided (feedback)' if USE_GRADCAM_FEEDBACK else 'unguided')} "
      f"parallel_train={ARGS.parallel_train or min(len(IDS), 2)}")

# ───────────────────────── LABELS ─────────────────────────
with open(LABEL_MAP_PATH, encoding="utf-8") as f:
    label2id: Dict[str, int] = json.load(f)
NUM_LABELS  = len(label2id)
LABEL_NAMES = {v: k for k, v in label2id.items()}
if label2id != TC_LABEL2ID:
    print("[WARNING] label2id.json DIFFERS from text_common.LABELS -> label ids may be inconsistent between "
          "server/client and G. Use the same label table everywhere.")

# ───────────────────────── GPU coordination ─────────────────────────
class GpuGate:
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

_GEMMA = {}
def get_gemma():
    if not _GEMMA:
        src = os.path.expanduser(ARGS.gen_model)
        tok = AutoTokenizer.from_pretrained(src)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if use_cuda:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        try:
            mdl = AutoModelForCausalLM.from_pretrained(src, torch_dtype=dtype, low_cpu_mem_usage=True)
        except ImportError:
            mdl = AutoModelForCausalLM.from_pretrained(src, torch_dtype=dtype)
        mdl.eval()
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
    toks = []
    for i, h in enumerate(heat):
        toks.append({"word": norm_word(h[0]), "position": h[1],
                     "index": h[3] if len(h) > 3 else i})
    return {"label_name": LABEL_NAMES[cls], "tokens": toks}

def _dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

class DistilBertClassifier(nn.Module):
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
        self.real_ids, self.real_mask = encode(self.tokenizer, self.real_texts)
        self.last_round_done = self._load_ckpt()
        self.offset    = max(0, self.last_round_done)
        self._load_past_synthetic()
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
        except Exception:
            self.scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)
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
        root = self.fb_root if USE_GRADCAM_FEEDBACK else self.local_root
        for j in sorted(pathlib.Path(root).glob("round_*/class_*/headlines.json")):
            cls = int(j.parent.name.split("_")[1])
            with open(j, encoding="utf-8") as f:
                for t in json.load(f):
                    if t and dedup_key(t) not in self.syn_seen:
                        self._add_syn(t, cls)

    @torch.no_grad()
    def _predict_labels(self, texts: List[str]) -> List[int]:
        self.model.eval()
        preds = []
        for i in range(0, len(texts), 64):
            enc = self.tokenizer(texts[i:i + 64], truncation=True, padding=True,
                                 max_length=MAX_LEN, return_tensors="pt").to(device)
            with torch.amp.autocast(device_type="cuda", enabled=use_cuda):
                preds += self.model(enc["input_ids"], attention_mask=enc["attention_mask"]).logits.argmax(1).tolist()
        return preds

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

    # guided generation ----
    def _generate_guided(self, mis: dict, rnd: int):
        base = os.path.join(self.fb_root, f"round_{rnd}")
        for cls_s, lst in mis.items():
            cls, gen = int(cls_s), []
            _dump(os.path.join(base, f"class_{cls}", "heatmaps.json"), lst)
            items = [to_fb(it["heatmap"], cls) for it in lst if it.get("heatmap")]
            passes = 0
            st = {"generated": 0, "text_ok": 0, "label_ok": 0}
            while items and len(gen) < N_PER_CLASS and passes < MAX_PASSES:
                passes += 1
                for s in range(0, len(items), HEATS_PER_BATCH):
                    if len(gen) >= N_PER_CLASS:
                        break
                    chunk   = items[s:s + HEATS_PER_BATCH]
                    prompts = [build_prompt(fb) for fb in chunk for _ in range(MAX_TRIES)]
                    outs    = gemma_generate(prompts, bs=len(prompts))
                    for j, fb in enumerate(chunk):
                        words = [t["word"] for t in fb["tokens"]]
                        mine  = outs[j * MAX_TRIES:(j + 1) * MAX_TRIES]
                        cands = list(dict.fromkeys(o for o in mine if self._text_ok(o, words)))
                        st["generated"] += len(mine); st["text_ok"] += len(cands)
                        if not cands:
                            continue
                        preds = self._predict_labels(cands)
                        good  = [c for c, p in zip(cands, preds) if (p == cls or not REQUIRE_PRED_MATCH)]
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

    # ---- DataGen without feedback ----
    def _generate_unguided(self, n: int, rnd: int):
        classes = random.choices(self.real_labels, k=n)
        outs = gemma_generate([build_prompt(None, LABEL_NAMES[c]) for c in classes], bs=20)
        keep = [(o, c) for o, c in zip(outs, classes) if self._text_ok(o, [])]
        if not keep:
            return
        preds = self._predict_labels([o for o, _ in keep])
        by_cls: Dict[int, List[str]] = {}
        for (o, c), p in zip(keep, preds):
            if (p == c or not REQUIRE_PRED_MATCH) and dedup_key(o) not in self.syn_seen:
                self._add_syn(o, c); by_cls.setdefault(c, []).append(o)
        for c, lst in by_cls.items():
            _dump(os.path.join(self.local_root, f"round_{rnd}", f"class_{c}", "headlines.json"), lst)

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

        # data generation
        n_before = len(self.syn_texts)
        mis = config.get("misclass_map")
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
            print(f"[Client {self.cid}] !!! DATA GENERATION FAILED in round {rnd}; training continues without "
                  f"the missing synthetic data:")
            traceback.print_exc()
            if use_cuda:
                gc.collect(); torch.cuda.empty_cache()
        n_new = len(self.syn_texts) - n_before
        if n_new:
            print(f"[Client {self.cid}] +{n_new} synthetic (total {len(self.syn_texts)})")
            pd.DataFrame({"text": self.syn_texts, "label": self.syn_labels}).to_csv(
                f"{self.base}/synthetic_{self.cid}_round{rnd}.csv", index=False)

        if self.syn_texts:
            s_ids, s_mask = encode(self.tokenizer, self.syn_texts)
            ids  = torch.cat([self.real_ids, s_ids]);   mask = torch.cat([self.real_mask, s_mask])
        else:
            ids, mask = self.real_ids, self.real_mask
        ds = EncodedDataset(ids, mask, self.real_labels + self.syn_labels)
        dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
        loss_fn = nn.CrossEntropyLoss()
        last_loss = 0.0

        with GATE.train():
            self.model.train()
            opt = optim.AdamW(self.model.parameters(), lr=LR)
            for ep in range(LOCAL_EPOCHS):
                self.status = f"round {rnd}: train epoch {ep + 1}/{LOCAL_EPOCHS}"
                run_loss, n_b = 0.0, 0
                for b in dl:
                    L = int(b["attention_mask"].sum(1).max())          # dynamic padding: ~1.4x faster, same result
                    x, m, y = (b["input_ids"][:, :L].to(device), b["attention_mask"][:, :L].to(device),
                               b["labels"].to(device))
                    with torch.amp.autocast(device_type="cuda", enabled=use_cuda):
                        logits = self.model(x, attention_mask=m).logits
                    loss = loss_fn(logits.float(), y)
                    opt.zero_grad()
                    self.scaler.scale(loss).backward()
                    self.scaler.step(opt)
                    self.scaler.update()
                    run_loss += loss.detach(); n_b += 1
                last_loss = float(run_loss) / max(n_b, 1)
                print(f"[Client {self.cid}] round {rnd} epoch {ep + 1}/{LOCAL_EPOCHS}: loss {last_loss:.4f}")
            self._save_ckpt(rnd)
            params, n = self.get_parameters(), len(ds)
            del opt
        del dl, ds
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        self.status = f"finished round {rnd}, waiting for the next round"
        print(f"[Client {self.cid}] finished round {rnd}")
        # train_loss lets the server evaluate trigger condition (2) "clients overfit their local data"
        return params, n, {"train_loss": last_loss, "client": self.cid}

    def evaluate(self, parameters, config):
        return 0.0, len(self.real_texts), {}      # the server evaluates by itself (fraction_eval=0)

    def get_properties(self, config=None):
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
        if "grpc_max_message_length" in inspect.signature(fl.client.start_numpy_client).parameters:
            kw["grpc_max_message_length"] = 536870912 + idx
        fl.client.start_numpy_client(server_address=SERVER_ADDRESS, client=client, **kw)
        client.status = "disconnected (the server finished)"
    except Exception:
        client.status = "ERROR (see traceback)"
        print(f"[Client {client.cid}] ERROR:")
        traceback.print_exc()

def heartbeat(clients, every: int = 60):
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