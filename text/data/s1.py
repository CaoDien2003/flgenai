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
        print(f"[Server] protobuf {_pb.__version__} > 3.20 -> PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python")
except Exception:
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import argparse, glob, json, traceback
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


import flwr_compat
print("[Server]", flwr_compat.apply())


_PRIV = os.path.expanduser("~/kt/pylibs")
if os.path.isdir(_PRIV) and _PRIV not in sys.path:
    sys.path.append(_PRIV)
os.environ.setdefault("HF_HOME", os.path.expanduser("~/kt/hf_cache"))
os.environ.setdefault("USE_TF", "0")

from transformers import AutoTokenizer, DistilBertForSequenceClassification

# ───────────────────────── CONFIG ─────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/kt"))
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
ARGS = ap.parse_args()

ROOT            = os.path.expanduser(ARGS.root)
CKPT_DIR        = f"{ROOT}/server_ckpt"
FB_LOG_DIR      = f"{ROOT}/server_feedback"
TEST_CSV        = f"{ROOT}/test.csv"
LABEL_MAP_PATH  = f"{ROOT}/label2id.json"
SERVER_ADDRESS  = ARGS.address
NUM_ROUNDS      = ARGS.rounds
NUM_CLIENTS     = ARGS.n_clients
BASE_MODEL      = ARGS.base_model
BEST_DIR        = f"{ROOT}/server_model/best"

USE_FEEDBACK    = not ARGS.unguided
MIN_ROUND       = ARGS.min_round
PLATEAU_DELTA   = 0.003
OVERFIT_TRAIN_LOSS = 0.10
COOLDOWN        = ARGS.cooldown
LOWEST_K_CLIENTS = ARGS.lowest_k
TOP_CLASSES     = ARGS.top_classes
TOP_M           = ARGS.top_m
TOP_K_TOKENS    = ARGS.top_k_tokens
MIN_CLASS_SUPPORT = 10
MAX_LEN         = 64
EVAL_BS         = 128
KEEP_CKPTS      = 3
MAX_EMPTY_ROUNDS = 3

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(FB_LOG_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STOP = set("""the and for with that this from have has had was were are been will would could should about into over
after before than then them they their there here what when where which while who whom whose your you our out not
but its it's his her she him he can may might must just more most some such only own same too very also say says
said new""".split())

with open(LABEL_MAP_PATH, encoding="utf-8") as f:
    label2id = json.load(f)
NUM_LABELS = len(label2id)

class DistilBertClassifier(nn.Module):
    def __init__(self, num_labels):
        super().__init__()
        self.model = DistilBertForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=num_labels)

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

TOKENIZER = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
MODEL     = DistilBertClassifier(NUM_LABELS).to(DEVICE)

_df        = pd.read_csv(TEST_CSV).dropna(subset=["text", "label"])
TEST_TEXTS = _df.text.astype(str).tolist()
TEST_Y     = _df.label.map(label2id).to_numpy()
assert not pd.isna(TEST_Y).any(), "Test CSV has labels that are not in label2id.json"
TEST_Y     = TEST_Y.astype(int)
_enc       = TOKENIZER(TEST_TEXTS, truncation=True, padding="max_length",
                       max_length=MAX_LEN, return_tensors="pt")
TEST_IDS, TEST_MASK = _enc["input_ids"], _enc["attention_mask"]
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
    out = []
    for i in range(0, N_TEST, EVAL_BS):
        mask = TEST_MASK[i:i + EVAL_BS]
        L    = int(mask.sum(1).max())                       # dynamic padding (identical output, faster)
        ids  = TEST_IDS[i:i + EVAL_BS][:, :L].to(DEVICE)
        mask = mask[:, :L].to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            logits = MODEL(ids, attention_mask=mask).logits
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def gradcam_words(text: str, label: int):
    enc = TOKENIZER(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    word_ids = enc.word_ids(0)
    ids, mask = enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)
    MODEL.eval()
    MODEL.zero_grad(set_to_none=True)
    with torch.enable_grad():
        out = MODEL.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        A   = out.hidden_states[-2]
        g,  = torch.autograd.grad(out.logits[0, label], A)
    alpha = g.mean(dim=1, keepdim=True)
    cam   = torch.relu((alpha * A).sum(-1))[0]
    if float(cam.sum()) <= 0:
        cam = (g * A).sum(-1)[0].abs()
    cam  = cam.detach().cpu().numpy()
    toks = TOKENIZER.convert_ids_to_tokens(ids[0].tolist())

    words = {}
    for t, (tok, wid) in enumerate(zip(toks, word_ids)):
        if wid is None:
            continue
        w = words.setdefault(wid, {"s": "", "score": 0.0})
        w["s"] += tok[2:] if tok.startswith("##") else tok
        w["score"] = max(w["score"], float(cam[t]))
    n = (max(words) + 1) if words else 1
    cands = []
    for wid, w in words.items():
        s = w["s"]
        if not s.isalpha() or len(s) < 3 or s in STOP:
            continue
        pos = "beginning" if wid < n / 3 else ("middle" if wid < 2 * n / 3 else "end")
        cands.append([s, pos, round(w["score"], 4), wid])
    cands.sort(key=lambda x: -x[2])
    return cands[:TOP_K_TOKENS]

#checkpoint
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
    except TypeError:
        return torch.load(latest, map_location="cpu")

def prune_ckpts():
    files = sorted(glob.glob(os.path.join(CKPT_DIR, "round_*.pt")), key=_round_of)
    for old in files[:-KEEP_CKPTS]:
        try:
            os.remove(old)
        except OSError:
            pass

def export_model(g_round: int, acc: float) -> None:
    cfg = MODEL.model.config
    cfg.id2label = {v: k for k, v in label2id.items()}
    cfg.label2id = dict(label2id)
    os.makedirs(BEST_DIR, exist_ok=True)
    MODEL.model.save_pretrained(BEST_DIR)
    TOKENIZER.save_pretrained(BEST_DIR)
    with open(os.path.join(BEST_DIR, "info.json"), "w") as f:
        json.dump({"global_round": g_round, "test_accuracy": acc}, f, indent=2)
    print(f"[Server] new best global model (round {g_round}, acc {acc:.4f}) saved to {BEST_DIR}")

def fatal(msg: str):
    print(f"[Server] FATAL: {msg}")
    sys.stdout.flush()
    os._exit(1)

class FeedbackFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, start_round=0, hist=None, **kw):
        super().__init__(**kw)
        self.start_round  = start_round
        self.hist         = hist or []
        self.prev_acc     = self.hist[-1]["test"] if self.hist else None
        self.prev_loss    = self.hist[-1]["loss"] if self.hist else None
        self.best_acc     = max([h["test"] for h in self.hist], default=-1.0)
        # global round numbers of the last trigger (so the cool-down survives a restart)
        self.last_trigger = max([h["round"] for h in self.hist if h.get("feedback")], default=-10**9)
        if self.hist and self.hist[-1].get("feedback"):
            # the feedback of that trigger only lived in memory of the previous process: allow a new trigger
            self.last_trigger = -10**9
        self.pending      = {}          # cid -> json string (feedback for the next round)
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

        g_round = self.start_round + server_round
        gw      = parameters_to_ndarrays(params)
        g_probs = predict_probs(gw)
        acc     = float((g_probs.argmax(1) == TEST_Y).mean())
        loss    = float(-np.log(g_probs[np.arange(N_TEST), TEST_Y] + 1e-12).mean())
        self._cache[server_round] = (loss, acc)
        if acc > self.best_acc:                              # MODEL currently holds W_g (see predict_probs)
            self.best_acc = acc
            export_model(g_round, acc)

        # lines 3-5: probabilities of W_g and of every W_i^l on D^t (computed EVERY round: it shows whether the
        # local models or the aggregation is the weak point, and Algorithm 1 reuses them when it triggers)
        names, shown, weights, probs = ["global"], ["global"], {"global": gw}, [g_probs]
        train_loss = {}
        for proxy, fit_res in results:
            w = parameters_to_ndarrays(fit_res.parameters)
            m = getattr(fit_res, "metrics", None) or {}
            names.append(proxy.cid); shown.append(str(m.get("client", proxy.cid)))
            weights[proxy.cid] = w; probs.append(predict_probs(w))
            if "train_loss" in m:
                train_loss[shown[-1]] = round(float(m["train_loss"]), 4)
        P = np.stack(probs)                                        # (M, N, C)
        client_acc = {shown[i]: round(float((P[i].argmax(1) == TEST_Y).mean()), 4) for i in range(1, len(names))}
        print(f"[Server] round {g_round}: client test acc {client_acc} | client train loss {train_loss} | "
              f"classes predicted by W_g: {len(np.unique(g_probs.argmax(1)))}/{NUM_LABELS}")

        enough   = g_round >= MIN_ROUND                                         # condition (1)
        overfit  = self._clients_overfit(results, loss)                         # condition (2)
        plateau  = self.prev_acc is not None and (acc - self.prev_acc) < PLATEAU_DELTA   # condition (3)
        cooled   = g_round - self.last_trigger >= COOLDOWN
        trigger  = enough and (overfit or plateau) and cooled                   # line 2
        print(f"[Server] round {g_round}: test acc = {acc:.4f} loss = {loss:.4f}  "
              f"plateau={plateau} overfit={overfit} trigger={trigger}")

        n_fb = 0
        if trigger:
            self.last_trigger = g_round
            self.gen_trigger  = True
            if USE_FEEDBACK:
                n_fb = self._build_feedback(g_round, names, shown, weights, P)
        self.prev_acc, self.prev_loss = acc, loss
        self.hist.append({"round": g_round, "test": acc, "loss": loss,
                          "feedback": trigger, "n_feedback_items": n_fb, "client_acc": json.dumps(client_acc)})
        pd.DataFrame(self.hist).to_csv(os.path.join(ROOT, "server_history.csv"), index=False)
        torch.save({"round": g_round, "parameters": params, "hist": self.hist},
                   os.path.join(CKPT_DIR, f"round_{g_round}.pt"))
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
        ar = np.arange(N_TEST)
        client_idx = list(range(1, len(names)))
        cacc = {i: float((P[i].argmax(1) == TEST_Y).mean()) for i in client_idx}
        chosen = sorted(client_idx, key=cacc.get)[:LOWEST_K_CLIENTS]
        print("[Server] feedback goes to the lowest-accuracy clients:", [shown[i] for i in chosen])

        # highest probability
        correct  = P.argmax(2) == TEST_Y[None, :]                  # (M, N)
        conf_y   = np.where(correct, P[:, ar, TEST_Y], -1.0)       # (M, N)
        best_m   = conf_y.argmax(0)
        has_good = correct.any(0)
        cls_cnt  = np.bincount(TEST_Y, minlength=NUM_LABELS)

        # the highest confidence
        plan = []                                                  # (client_idx, cls, sample_idx, wrong_conf)
        for ci in chosen:
            pred  = P[ci].argmax(1)
            wrong = pred != TEST_Y
            err   = np.bincount(TEST_Y[wrong], minlength=NUM_LABELS) / np.maximum(cls_cnt, 1)
            usable = lambda c: bool(np.any(wrong & (TEST_Y == c) & has_good))
            order = [c for c in np.argsort(-err) if cls_cnt[c] >= MIN_CLASS_SUPPORT and err[c] > 0 and usable(c)]
            skipped = [int(c) for c in np.argsort(-err)[:TOP_CLASSES]
                       if cls_cnt[c] >= MIN_CLASS_SUPPORT and err[c] > 0 and not usable(c)]
            if skipped:
                print(f"[Server]   {shown[ci]}: classes {skipped} have a high error rate but NO model predicts any "
                      f"of their test samples correctly -> no feedback possible for them yet")
            for c in order[:TOP_CLASSES]:
                idx = np.where(wrong & (TEST_Y == c) & has_good)[0]
                idx = idx[np.argsort(-P[ci][idx, pred[idx]])][:TOP_M]
                print(f"[Server]   {shown[ci]} class {int(c)}: error rate {err[c]:.3f}, {len(idx)} samples selected")
                for i in idx:
                    plan.append((ci, int(c), int(i), float(P[ci][i, pred[i]])))

        fb = {ci: {} for ci in chosen}
        by_model = {}
        for item in plan:
            by_model.setdefault(int(best_m[item[2]]), []).append(item)
        for m, items in by_model.items():                          # load each model once
            set_weights(weights[names[m]])
            for ci, c, i, wc in items:
                heat = gradcam_words(TEST_TEXTS[i], c)
                if heat:
                    fb[ci].setdefault(str(c), []).append(
                        {"heatmap": heat, "wrong_conf": round(wc, 4)})

        total = 0
        for ci in chosen:
            if fb[ci]:
                self.pending[names[ci]] = json.dumps(fb[ci])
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
    if hasattr(fl.common, "ndarrays_to_parameters"):
        kw.update(fraction_evaluate=0.0, min_evaluate_clients=0)
    else:
        kw.update(fraction_eval=0.0, min_eval_clients=0)
    strategy = FeedbackFedAvg(**kw)

    remaining = NUM_ROUNDS - start
    if remaining <= 0:
        raise SystemExit(f"[Server] already ran {start}/{NUM_ROUNDS} rounds. "
                         f"To start a fresh run delete/rename {CKPT_DIR}")
    print(f"[Server] start at round {start}, running {remaining} more rounds (total {NUM_ROUNDS}), "
          f"waiting for {NUM_CLIENTS} clients; feedback={'ON' if USE_FEEDBACK else 'OFF (unguided)'}")
    cfg = (fl.server.ServerConfig(num_rounds=remaining)
           if hasattr(fl.server, "ServerConfig") else {"num_rounds": remaining})
    fl.server.start_server(server_address=SERVER_ADDRESS, config=cfg, strategy=strategy)