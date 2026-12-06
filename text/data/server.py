import os, sys
try:                                           # flush every line, also when stdout is redirected (nohup > log)
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

# Old flwr (protoc < 3.19 generated code) + new protobuf: use the pure-Python parser.
# MUST be set BEFORE importing flwr or anything else that imports protobuf.
try:
    import google.protobuf as _pb
    _v = tuple(int(x) for x in _pb.__version__.split(".")[:2])
    if _v > (3, 20):
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
        print(f"[Server] protobuf {_pb.__version__} > 3.20 -> PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python")
except Exception:
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import argparse, glob, json, time, traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import flwr as fl
from flwr.common import FitIns
try:
    from flwr.common import parameters_to_ndarrays, ndarrays_to_parameters
except ImportError:      # flwr < 1.0
    from flwr.common import parameters_to_weights as parameters_to_ndarrays
    from flwr.common import weights_to_parameters as ndarrays_to_parameters

# Fix "0 results and N failures": flwr 0.19 cannot serialise a non-empty config with protobuf >= 4.x.
import flwr_compat
print("[Server]", flwr_compat.apply())

# Privately installed libraries (pip3 install --target ~/kt/pylibs transformers). Appended, not inserted,
# so the packages already present on the server keep priority.
_PRIV = os.path.expanduser("~/kt/pylibs")
if os.path.isdir(_PRIV) and _PRIV not in sys.path:
    sys.path.append(_PRIV)
os.environ.setdefault("HF_HOME", os.path.expanduser("~/kt/hf_cache"))
os.environ.setdefault("USE_TF", "0")

from transformers import AutoTokenizer, DistilBertForSequenceClassification

# ───────────────────────── CONFIG ─────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/kt/split_noniid"),
                help="folder with test.csv + label2id.json; every output (ckpt, history, metrics, feedback) goes here")
ap.add_argument("--address", default="0.0.0.0:8080")
ap.add_argument("--n_clients", type=int, default=5)
ap.add_argument("--rounds", type=int, default=100, help="TOTAL number of rounds (resumes from server_ckpt)")
ap.add_argument("--base_model", default="distilbert-base-uncased")
ap.add_argument("--unguided", action="store_true", help="ablation: DataGen WITHOUT feedback")
ap.add_argument("--min_round", type=int, default=5, help="trigger condition (1): enough rounds done")
ap.add_argument("--cooldown", type=int, default=5, help="minimum rounds between two feedback triggers")
ap.add_argument("--lowest_k", type=int, default=3, help="feedback goes to the k lowest-accuracy clients")
ap.add_argument("--top_classes", type=int, default=3, help="classes with the highest error rate per client")
ap.add_argument("--top_m", type=int, default=40, help="top-m confidently mispredicted samples per class")
ap.add_argument("--top_k_tokens", type=int, default=4, help="top-k Grad-CAM tokens per feedback item")
ap.add_argument("--eval_locals", choices=["trigger", "always"], default="trigger",
                help="evaluate every client model on the test set only in feedback rounds (fast, default) or "
                     "every round (logs client_acc every round)")
ap.add_argument("--class_rank", choices=["count", "rate"], default="count",
                help="how the feedback classes of a client are chosen: 'count' = most misclassified test samples "
                     "(the accuracy that can be won back), 'rate' = highest error rate (old behaviour: favours tiny "
                     "classes such as TASTE/IMPACT/STYLE with < 1%% of the test set)")
ap.add_argument("--fallback_trusted", action="store_true",
                help="extension (not in the paper): a test sample that NO model predicts correctly still gets feedback; "
                     "its 'trusted' model is the one with the highest probability of the true label and Grad-CAM is "
                     "taken for the true label on that model. Without it (paper, line 9) a class no model has learned "
                     "yet (e.g. WORLD NEWS, always predicted as THE WORLDPOST) never gets feedback, so never gets data")
ap.add_argument("--prior_match", action="store_true",
                help="extension (not in the paper): the server adds a per-class bias to W_g so that its mean prediction "
                     "on D^t matches the class frequencies of D^t (42 numbers the server already has, Algorithm 1 uses "
                     "the labels of D^t). Fixes the label shift between the clients and D^t (TRAVEL = 22.6%% of D^t, "
                     "~1.4%% of the client data). Reported as 'acc_pm' next to the raw accuracy; the best model is "
                     "chosen and exported WITH the bias. Trigger, feedback and the W_g sent to clients stay raw")
ARGS = ap.parse_args()

ROOT            = os.path.expanduser(ARGS.root)
CKPT_DIR        = f"{ROOT}/server_ckpt"
FB_LOG_DIR      = f"{ROOT}/server_feedback"
METRIC_DIR      = f"{ROOT}/metrics"          # per-class report of W_g every round
TEST_CSV        = f"{ROOT}/test.csv"        # columns: text, label (label name)
LABEL_MAP_PATH  = f"{ROOT}/label2id.json"   # the SAME file the clients use
SERVER_ADDRESS  = ARGS.address
NUM_ROUNDS      = ARGS.rounds
NUM_CLIENTS     = ARGS.n_clients
BASE_MODEL      = ARGS.base_model
BEST_DIR        = f"{ROOT}/server_model/best"   # the best global model as a normal Hugging Face folder

USE_FEEDBACK    = not ARGS.unguided
MIN_ROUND       = ARGS.min_round
PLATEAU_DELTA   = 0.003     # condition (3): accuracy gain < delta (or a drop) w.r.t. the previous round
OVERFIT_TRAIN_LOSS = 0.10   # condition (2): clients' mean train loss below this while the global test loss rises
COOLDOWN        = ARGS.cooldown
LOWEST_K_CLIENTS = ARGS.lowest_k
TOP_CLASSES     = ARGS.top_classes
TOP_M           = ARGS.top_m
TOP_K_TOKENS    = ARGS.top_k_tokens
MIN_CLASS_SUPPORT = 10
MAX_LEN         = 64
EVAL_BS         = 128
KEEP_CKPTS      = 3         # a checkpoint is ~270MB: keep only the newest ones
MAX_EMPTY_ROUNDS = 3        # stop instead of burning rounds when no client result arrives

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(FB_LOG_DIR, exist_ok=True)
os.makedirs(METRIC_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STOP = set("""the and for with that this from have has had was were are been will would could should about into over
after before than then them they their there here what when where which while who whom whose your you our out not
but its it's his her she him he can may might must just more most some such only own same too very also say says
said new""".split())
try:                                    # the much larger list of text_common ("how", "these", "between", ...)
    from text_common import STOPWORDS as _TC_STOP
    STOP |= set(_TC_STOP)
except Exception:
    pass
STOP |= set("give get got make made always again begin even every many much ever still really".split())

# ───────────────────────── DATA / MODEL ─────────────────────────
with open(LABEL_MAP_PATH, encoding="utf-8") as f:
    label2id = json.load(f)
NUM_LABELS = len(label2id)

class DistilBertClassifier(nn.Module):              # MUST be identical to the client (same parameter names)
    def __init__(self, num_labels):
        super().__init__()
        self.model = DistilBertForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=num_labels)

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

TOKENIZER = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
MODEL     = DistilBertClassifier(NUM_LABELS).to(DEVICE)
MODEL_DTYPES = [v.detach().cpu().numpy().dtype for v in MODEL.state_dict().values()]

_df        = pd.read_csv(TEST_CSV).dropna(subset=["text", "label"])
TEST_TEXTS = _df.text.astype(str).tolist()
TEST_Y     = _df.label.map(label2id).to_numpy()
assert not pd.isna(TEST_Y).any(), "Test CSV has labels that are not in label2id.json"
TEST_Y     = TEST_Y.astype(int)
_enc       = TOKENIZER(TEST_TEXTS, truncation=True, padding="max_length",
                       max_length=MAX_LEN, return_tensors="pt")
TEST_IDS, TEST_MASK = _enc["input_ids"], _enc["attention_mask"]
EVAL_ORDER = torch.argsort(TEST_MASK.sum(1))       # length-sorted evaluation: ~25% faster on 32k test samples
N_TEST = len(TEST_Y)
print(f"[Server] test samples = {N_TEST}, labels = {NUM_LABELS}, device = {DEVICE}")

def set_weights(ndarrays):
    sd = MODEL.state_dict()
    assert len(ndarrays) == len(sd)
    for (k, v), p in zip(sd.items(), ndarrays):
        sd[k] = torch.tensor(p, dtype=v.dtype)
    MODEL.load_state_dict(sd, strict=True)

@torch.no_grad()
def predict_probs(ndarrays) -> np.ndarray:
    set_weights(ndarrays)
    MODEL.eval()
    out = np.empty((N_TEST, NUM_LABELS), dtype=np.float32)
    for i in range(0, N_TEST, EVAL_BS):
        o    = EVAL_ORDER[i:i + EVAL_BS]                    # samples of similar length together -> less padding
        mask = TEST_MASK[o]
        L    = int(mask.sum(1).max())                       # dynamic padding (identical output, faster)
        ids  = TEST_IDS[o][:, :L].to(DEVICE)
        mask = mask[:, :L].to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            logits = MODEL(ids, attention_mask=mask).logits
        out[o.numpy()] = torch.softmax(logits.float(), -1).cpu().numpy()   # back to the original order
    return out

from sklearn.metrics import precision_recall_fscore_support

def scores(probs: np.ndarray) -> dict:
    """accuracy, loss, macro + weighted precision / recall / F1 of one model on D^t."""
    pred = probs.argmax(1)
    out = {"accuracy": float((pred == TEST_Y).mean()),
           "loss": float(-np.log(probs[np.arange(N_TEST), TEST_Y] + 1e-12).mean())}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(TEST_Y, pred, labels=list(range(NUM_LABELS)),
                                                     average=avg, zero_division=0)
        out.update({f"precision_{avg}": float(p), f"recall_{avg}": float(r), f"f1_{avg}": float(f)})
    return out

def per_class_report(probs: np.ndarray) -> pd.DataFrame:
    pred = probs.argmax(1)
    p, r, f, n = precision_recall_fscore_support(TEST_Y, pred, labels=list(range(NUM_LABELS)), zero_division=0)
    names = {v: k for k, v in label2id.items()}
    return pd.DataFrame({"id": range(NUM_LABELS), "class": [names[i] for i in range(NUM_LABELS)],
                         "support": n, "precision": p.round(4), "recall": r.round(4), "f1": f.round(4),
                         "n_predicted": np.bincount(pred, minlength=NUM_LABELS)})

# ───────────────────────── Grad-CAM for text ─────────────────────────
def gradcam_words(text: str, label: int):
    """Grad-CAM on the hidden state of the second-to-last transformer layer.
    (DistilBERT feeds only the [CLS] token of the last layer to the classifier, so the gradient w.r.t. the other
    tokens of the last layer is zero -> hidden_states[-2] is used instead.)
    Returns the top-k [[word, 'beginning'|'middle'|'end', score, word_index], ...]."""
    enc = TOKENIZER(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    word_ids = enc.word_ids(0)
    ids, mask = enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)
    MODEL.eval()
    MODEL.zero_grad(set_to_none=True)
    with torch.enable_grad():
        out = MODEL.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        A   = out.hidden_states[-2]                       # (1, T, H)
        g,  = torch.autograd.grad(out.logits[0, label], A)
    alpha = g.mean(dim=1, keepdim=True)                   # channel weights (Grad-CAM)
    cam   = torch.relu((alpha * A).sum(-1))[0]
    if float(cam.sum()) <= 0:
        cam = (g * A).sum(-1)[0].abs()
    cam  = cam.detach().cpu().numpy()
    toks = TOKENIZER.convert_ids_to_tokens(ids[0].tolist())

    words = {}                                            # merge word pieces back into words
    for t, (tok, wid) in enumerate(zip(toks, word_ids)):
        if wid is None:
            continue
        w = words.setdefault(wid, {"s": "", "score": 0.0})
        w["s"] += tok[2:] if tok.startswith("##") else tok
        w["score"] = max(w["score"], float(cam[t]))
    n = (max(words) + 1) if words else 1
    best = {}                                             # one entry per distinct word (its best occurrence);
    for wid, w in words.items():                          # before, "lessons", "breonna", ... could fill 2 of the k slots
        s = w["s"]
        if not s.isalpha() or len(s) < 3 or s in STOP:
            continue
        if s not in best or w["score"] > best[s][2]:
            pos = "beginning" if wid < n / 3 else ("middle" if wid < 2 * n / 3 else "end")
            best[s] = [s, pos, round(w["score"], 4), wid]   # wid: word index, lets the client order tokens in the prompt
    cands = sorted(best.values(), key=lambda x: -x[2])
    return cands[:TOP_K_TOKENS]

# ───────────────────────── Checkpoint ─────────────────────────
def _round_of(path: str) -> int:
    return int(os.path.basename(path).split("_")[1].split(".")[0])

def load_latest_ckpt():
    files = glob.glob(os.path.join(CKPT_DIR, "round_*.pt"))
    if not files:
        return None
    latest = max(files, key=_round_of)
    print(f"[Server] resume from {latest}")
    try:
        return torch.load(latest, map_location="cpu", weights_only=False)
    except TypeError:                                   # old torch without the weights_only argument
        return torch.load(latest, map_location="cpu")

def prune_ckpts():
    files = sorted(glob.glob(os.path.join(CKPT_DIR, "round_*.pt")), key=_round_of)
    for old in files[:-KEEP_CKPTS]:
        try:
            os.remove(old)
        except OSError:
            pass

def fit_prior_bias(probs: np.ndarray, idx=None, iters: int = 300) -> np.ndarray:
    """Per-class bias b (added to the logits) such that mean softmax(log p + b) over D^t[idx] = class frequency of
    D^t[idx]. Fixed-point iteration b += log(target) - log(mean prediction)."""
    idx = np.arange(len(probs)) if idx is None else idx
    lp  = np.log(probs[idx] + 1e-12)
    tgt = np.bincount(TEST_Y[idx], minlength=NUM_LABELS) / len(idx) + 1e-9
    b = np.zeros(NUM_LABELS)
    for _ in range(iters):
        z = lp + b; z -= z.max(1, keepdims=True); q = np.exp(z); q /= q.sum(1, keepdims=True)
        b += np.log(tgt) - np.log(q.mean(0) + 1e-9)
    return b

def apply_bias(probs: np.ndarray, b: np.ndarray) -> np.ndarray:
    z = np.log(probs + 1e-12) + b
    z -= z.max(1, keepdims=True); q = np.exp(z)
    return q / q.sum(1, keepdims=True)

def export_model(g_round: int, acc: float, bias=None) -> None:
    """Save the global model that is currently loaded in MODEL as a Hugging Face folder (+ tokenizer + label names),
    so it can be opened with AutoModelForSequenceClassification / predict.py without Flower."""
    cfg = MODEL.model.config
    cfg.id2label = {v: k for k, v in label2id.items()}
    cfg.label2id = dict(label2id)
    os.makedirs(BEST_DIR, exist_ok=True)
    clf = MODEL.model.classifier.bias
    if bias is not None:                                  # --prior_match: bake the bias into the exported model
        with torch.no_grad():
            clf += torch.as_tensor(bias, dtype=clf.dtype, device=clf.device)
    MODEL.model.save_pretrained(BEST_DIR)
    if bias is not None:
        with torch.no_grad():
            clf -= torch.as_tensor(bias, dtype=clf.dtype, device=clf.device)
    TOKENIZER.save_pretrained(BEST_DIR)
    with open(os.path.join(BEST_DIR, "info.json"), "w") as f:
        json.dump({"global_round": g_round, "test_accuracy": acc, "prior_matched": bias is not None}, f, indent=2)
    print(f"[Server] new best global model (round {g_round}, acc {acc:.4f}) saved to {BEST_DIR}")

def fatal(msg: str):
    """Abort the whole process (the gRPC server threads would otherwise keep it alive)."""
    print(f"[Server] FATAL: {msg}")
    sys.stdout.flush()
    os._exit(1)

# ───────────────────────── Strategy ─────────────────────────
class FeedbackFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, start_round=0, hist=None, **kw):
        super().__init__(**kw)
        self.start_round  = start_round
        self.hist         = hist or []
        self.prev_acc     = self.hist[-1]["test"] if self.hist else None
        self.prev_loss    = self.hist[-1]["loss"] if self.hist else None
        self.best_acc     = max([h.get("test_prior_matched") or h["test"] for h in self.hist], default=-1.0)
        # global round numbers of the last trigger (so the cool-down survives a restart)
        self.last_trigger = max([h["round"] for h in self.hist if h.get("feedback")], default=-10**9)
        if self.hist and self.hist[-1].get("feedback"):
            # the feedback of that trigger only lived in memory of the previous process: allow a new trigger
            self.last_trigger = -10**9
        self.pending      = {}          # cid -> JSON string (feedback for the next round)
        self.gen_trigger  = False
        self.empty_rounds = 0
        self._cache       = {}          # server_round -> (loss, acc)

    # ---- send W_g + feedback ----
    def configure_fit(self, server_round=None, parameters=None, client_manager=None, rnd=None):
        server_round = server_round if server_round is not None else rnd
        pairs, out = super().configure_fit(server_round, parameters, client_manager), []
        for proxy, ins in pairs:
            cfg = dict(ins.config)
            cfg["server_round"] = int(server_round)
            cfg["global_round"] = int(self.start_round + server_round)
            if self.gen_trigger:
                cfg["gen_trigger"] = 1
            if proxy.cid in self.pending:
                cfg["misclass_map"] = self.pending[proxy.cid]
            out.append((proxy, FitIns(ins.parameters, cfg)))
        self.pending, self.gen_trigger = {}, False
        self._t_round = time.time()                                # start of the fit round (clients start now)
        return out

    # ---- Algorithm 1 ----
    def aggregate_fit(self, server_round=None, results=None, failures=None, rnd=None):
        server_round = server_round if server_round is not None else rnd
        self._last_round = server_round                      # used by evaluate() in old flwr
        results, failures = results or [], failures or []

        # Flower only logs "N failures"; print the real exceptions.
        for fail in failures:
            print(f"[Server] round {server_round}: client failure -> {type(fail).__name__}: {fail}")
            if isinstance(fail, BaseException):
                traceback.print_exception(type(fail), fail, fail.__traceback__)

        _agg = super().aggregate_fit(server_round, results, failures)   # line 1
        params, metrics = _agg if isinstance(_agg, tuple) else (_agg, {})
        if params is None:
            self.empty_rounds += 1
            print(f"[Server] round {server_round}: no aggregated model "
                  f"({len(results)} results, {len(failures)} failures) [{self.empty_rounds}/{MAX_EMPTY_ROUNDS}]")
            if self.empty_rounds >= MAX_EMPTY_ROUNDS:
                fatal("no client produced a result for several rounds; check clients.log and the failures above")
            return params, metrics
        self.empty_rounds = 0
        # flwr 0.19 FedAvg returns float64 arrays: 2x the size of the float32 model (536 MB per client per round,
        # ~1 MB under the 512 MiB gRPC message limit, 835 MB checkpoints). Cast back to the model's dtypes.
        params = ndarrays_to_parameters([w.astype(d, copy=False)
                                         for w, d in zip(parameters_to_ndarrays(params), MODEL_DTYPES)])

        g_round = self.start_round + server_round
        t_fit   = time.time() - getattr(self, "_t_round", time.time())   # clients: datagen + local training
        t0      = time.time()
        gw      = parameters_to_ndarrays(params)
        g_probs = predict_probs(gw)
        sc      = scores(g_probs)
        acc, loss = sc["accuracy"], sc["loss"]
        per_class_report(g_probs).to_csv(os.path.join(METRIC_DIR, f"per_class_round_{g_round}.csv"), index=False)
        self._cache[server_round] = (loss, acc)
        acc_pm, bias = None, None
        if ARGS.prior_match:
            bias   = fit_prior_bias(g_probs)
            acc_pm = float((apply_bias(g_probs, bias).argmax(1) == TEST_Y).mean())
            ev, od = np.arange(0, N_TEST, 2), np.arange(1, N_TEST, 2)   # sanity check: fit on one half, test on the other
            b_half = fit_prior_bias(g_probs, ev)
            acc_cv = float((apply_bias(g_probs[od], b_half).argmax(1) == TEST_Y[od]).mean())
            print(f"[Server] round {g_round}: prior-matched acc_pm = {acc_pm:.4f} (raw {acc:.4f}; bias fitted on half of "
                  f"D^t, tested on the other half: {acc_cv:.4f})")
        sel = acc_pm if acc_pm is not None else acc
        if sel > self.best_acc:                              # MODEL currently holds W_g (see predict_probs)
            self.best_acc = sel
            export_model(g_round, sel, bias)

        enough   = g_round >= MIN_ROUND                                         # condition (1)
        overfit  = self._clients_overfit(results, loss)                         # condition (2)
        plateau  = self.prev_acc is not None and (acc - self.prev_acc) < PLATEAU_DELTA   # condition (3)
        cooled   = g_round - self.last_trigger >= COOLDOWN
        trigger  = enough and (overfit or plateau) and cooled                   # line 2

        # lines 3-5: probabilities of every W_i^l on D^t. The trigger needs only W_g, so with --eval_locals trigger
        # (default) the local models are evaluated only when Algorithm 1 actually runs: on a 32k test set this
        # saves ~25 s per client per round.
        names, shown, weights, probs = ["global"], ["global"], {"global": gw}, [g_probs]
        train_loss = {}
        need_locals = ARGS.eval_locals == "always" or (trigger and USE_FEEDBACK)
        for proxy, fit_res in results:
            m = getattr(fit_res, "metrics", None) or {}
            names.append(proxy.cid); shown.append(str(m.get("client", proxy.cid)))
            if need_locals:
                w = parameters_to_ndarrays(fit_res.parameters)
                weights[proxy.cid] = w; probs.append(predict_probs(w))
            if "train_loss" in m:
                train_loss[shown[-1]] = round(float(m["train_loss"]), 4)
        P = np.stack(probs) if need_locals else None               # (M, N, C)
        client_sc  = {shown[i]: scores(P[i]) for i in range(1, len(names))} if need_locals else {}
        client_acc = {k: round(v["accuracy"], 4) for k, v in client_sc.items()}
        client_f1  = {k: round(v["f1_macro"], 4) for k, v in client_sc.items()}
        # what every client reported about its own round (time, data, synthetic samples)
        client_stats = {}
        for proxy, fit_res in results:
            m = getattr(fit_res, "metrics", None) or {}
            client_stats[str(m.get("client", proxy.cid))] = {k: (round(v, 2) if isinstance(v, float) else v)
                                                             for k, v in m.items() if k != "client"}
        t_eval = time.time() - t0
        print(f"[Server] round {g_round}: client test acc {client_acc or '(not evaluated)'} | "
              f"client train loss {train_loss} | classes predicted by W_g: "
              f"{len(np.unique(g_probs.argmax(1)))}/{NUM_LABELS}")
        print(f"[Server] round {g_round}: test acc = {acc:.4f} loss = {loss:.4f} "
              f"P/R/F1 macro = {sc['precision_macro']:.4f}/{sc['recall_macro']:.4f}/{sc['f1_macro']:.4f} "
              f"F1 weighted = {sc['f1_weighted']:.4f}  plateau={plateau} overfit={overfit} trigger={trigger}")

        n_fb, t1 = 0, time.time()
        if trigger:
            self.last_trigger = g_round
            self.gen_trigger  = True
            if USE_FEEDBACK:
                n_fb = self._build_feedback(g_round, names, shown, weights, P)
        self.prev_acc, self.prev_loss = acc, loss
        t_fb = time.time() - t1
        self.hist.append({"round": g_round, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "test": acc, "loss": loss, **({"test_prior_matched": acc_pm} if acc_pm is not None else {}),
                          **{k: round(v, 4) for k, v in sc.items() if k not in ("accuracy", "loss")},
                          "feedback": trigger, "n_feedback_items": n_fb,
                          "fit_time_s": round(t_fit, 1), "eval_time_s": round(t_eval, 1),
                          "feedback_time_s": round(t_fb, 1),
                          "client_acc": json.dumps(client_acc), "client_f1_macro": json.dumps(client_f1),
                          "client_stats": json.dumps(client_stats)})
        print(f"[Server] round {g_round}: time fit {t_fit:.0f}s | eval {t_eval:.0f}s | feedback {t_fb:.0f}s")
        pd.DataFrame(self.hist).to_csv(os.path.join(ROOT, "server_history.csv"), index=False)
        torch.save({"round": g_round, "parameters": params, "hist": self.hist},
                   os.path.join(CKPT_DIR, f"round_{g_round}.pt"), pickle_protocol=4)
        prune_ckpts()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()        # leave VRAM to the clients' Gemma (same GPU)
        return params, metrics

    def _clients_overfit(self, results, loss) -> bool:
        """Condition (2): clients fit their local data (train loss ~ 0) while the global test loss gets worse."""
        losses = [fr.metrics["train_loss"] for _, fr in results
                  if getattr(fr, "metrics", None) and "train_loss" in fr.metrics]
        if not losses or self.prev_loss is None:
            return False
        return float(np.mean(losses)) < OVERFIT_TRAIN_LOSS and loss > self.prev_loss

    def _build_feedback(self, g_round, names, shown, weights, P) -> int:
        # names: connection ids ("global", cid, ...), shown: readable client names, P: (M, N, C) probabilities
        ar = np.arange(N_TEST)
        client_idx = list(range(1, len(names)))
        cacc = {i: float((P[i].argmax(1) == TEST_Y).mean()) for i in client_idx}
        chosen = sorted(client_idx, key=cacc.get)[:LOWEST_K_CLIENTS]
        print("[Server] feedback goes to the lowest-accuracy clients:", [shown[i] for i in chosen])

        # lines 7-11: the "trusted" model of a sample = the one that predicts the label correctly with the
        # highest probability
        correct  = P.argmax(2) == TEST_Y[None, :]                  # (M, N)
        conf_y   = np.where(correct, P[:, ar, TEST_Y], -1.0)       # (M, N)
        best_m   = conf_y.argmax(0)
        has_good = correct.any(0)
        if ARGS.fallback_trusted:                                  # extension: highest p(true label), even if wrong
            best_m   = np.where(has_good, best_m, P[:, ar, TEST_Y].argmax(0))
            has_good = np.ones_like(has_good)
        cls_cnt  = np.bincount(TEST_Y, minlength=NUM_LABELS)

        # lines 12-21: per client, in the classes with the highest error rate, the samples it mispredicts with
        # the highest confidence
        plan = []                                                  # (client_idx, cls, sample_idx, wrong_conf)
        for ci in chosen:
            pred  = P[ci].argmax(1)
            wrong = pred != TEST_Y
            n_err = np.bincount(TEST_Y[wrong], minlength=NUM_LABELS)
            err   = n_err / np.maximum(cls_cnt, 1)
            # Rank by the NUMBER of mispredicted test samples (default): HEALTHY LIVING alone holds ~750 errors
            # (12% of D^t), TASTE ~70. Ranking by the error RATE sent c0 TASTE feedback in all 5 triggers.
            rank  = n_err if ARGS.class_rank == "count" else err
            # Only classes that can actually yield feedback count: line 9 needs at least one model that predicts
            # the sample correctly, so a class that NO model has learned yet cannot be explained to the client.
            usable = lambda c: bool(np.any(wrong & (TEST_Y == c) & has_good))
            order = [c for c in np.argsort(-rank) if cls_cnt[c] >= MIN_CLASS_SUPPORT and err[c] > 0 and usable(c)]
            skipped = [int(c) for c in np.argsort(-rank)[:TOP_CLASSES]
                       if cls_cnt[c] >= MIN_CLASS_SUPPORT and err[c] > 0 and not usable(c)]
            if skipped:
                print(f"[Server]   {shown[ci]}: classes {skipped} have a high error rate but NO model predicts any "
                      f"of their test samples correctly -> no feedback possible for them yet")
            for c in order[:TOP_CLASSES]:
                idx = np.where(wrong & (TEST_Y == c) & has_good)[0]
                idx = idx[np.argsort(-P[ci][idx, pred[idx]])][:TOP_M]
                print(f"[Server]   {shown[ci]} class {int(c)}: {int(n_err[c])} errors, error rate {err[c]:.3f}, "
                      f"{len(idx)} samples selected")
                for i in idx:
                    plan.append((ci, int(c), int(i), float(P[ci][i, pred[i]])))

        fb = {ci: {} for ci in chosen}
        by_model = {}
        for item in plan:
            by_model.setdefault(int(best_m[item[2]]), []).append(item)
        for m, items in by_model.items():                          # load each model once
            set_weights(weights[names[m]])
            for ci, c, i, wc in items:
                heat = gradcam_words(TEST_TEXTS[i], c)             # line 10
                if heat:
                    fb[ci].setdefault(str(c), []).append(
                        {"heatmap": heat, "wrong_conf": round(wc, 4)})   # line 11 (the text itself is NOT sent)

        total = 0
        for ci in chosen:
            if fb[ci]:
                self.pending[names[ci]] = json.dumps(fb[ci])       # line 21
                total += sum(len(v) for v in fb[ci].values())
        with open(os.path.join(FB_LOG_DIR, f"feedback_round_{g_round}.json"), "w") as f:
            json.dump({shown[ci]: fb[ci] for ci in chosen}, f, indent=2)
        return total

    # ---- centralised evaluation on the server's test set ----
    def evaluate(self, *args, **kw):
        parameters   = kw["parameters"] if "parameters" in kw else args[-1]
        server_round = args[0] if len(args) == 2 else getattr(self, "_last_round", None)
        if server_round in self._cache:
            loss, acc = self._cache[server_round]
        else:
            probs = predict_probs(parameters_to_ndarrays(parameters))
            acc   = float((probs.argmax(1) == TEST_Y).mean())
            loss  = float(-np.log(probs[np.arange(N_TEST), TEST_Y] + 1e-12).mean())
        return loss, {"accuracy": acc}

# ───────────────────────── MAIN ─────────────────────────
if __name__ == "__main__":
    ck = load_latest_ckpt()
    if ck:
        init, start, hist = ck["parameters"], ck["round"], ck.get("hist", [])
    else:
        init  = ndarrays_to_parameters([v.cpu().numpy() for v in MODEL.state_dict().values()])
        start, hist = 0, []

    kw = dict(start_round=start, hist=hist,
              fraction_fit=1.0, min_fit_clients=NUM_CLIENTS,
              min_available_clients=NUM_CLIENTS, initial_parameters=init)
    if hasattr(fl.common, "ndarrays_to_parameters"):     # flwr >= 1.0
        kw.update(fraction_evaluate=0.0, min_evaluate_clients=0)
    else:                                                # flwr < 1.0
        kw.update(fraction_eval=0.0, min_eval_clients=0)
    strategy = FeedbackFedAvg(**kw)

    # NUM_ROUNDS = TOTAL number of rounds. If server_ckpt already has a checkpoint only the rest is run.
    remaining = NUM_ROUNDS - start
    if remaining <= 0:
        raise SystemExit(f"[Server] already ran {start}/{NUM_ROUNDS} rounds. "
                         f"To start a fresh run delete/rename {CKPT_DIR}")
    print(f"[Server] start at round {start}, running {remaining} more rounds (total {NUM_ROUNDS}), "
          f"waiting for {NUM_CLIENTS} clients; feedback={'ON' if USE_FEEDBACK else 'OFF (unguided)'}"
          f"{' + fallback trusted model (extension)' if USE_FEEDBACK and ARGS.fallback_trusted else ''}"
          f"{' | prior matching on D^t (extension)' if ARGS.prior_match else ''}")
    cfg = (fl.server.ServerConfig(num_rounds=remaining)
           if hasattr(fl.server, "ServerConfig") else {"num_rounds": remaining})
    fl.server.start_server(server_address=SERVER_ADDRESS, config=cfg, strategy=strategy)
