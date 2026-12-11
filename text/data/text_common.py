import re
import unicodedata
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    DistilBertConfig,
    DistilBertForSequenceClassification,
)

LABELS: List[str] = [
    "ARTS", "ARTS & CULTURE", "BLACK VOICES", "BUSINESS", "COLLEGE", "COMEDY",
    "CRIME", "CULTURE & ARTS", "DIVORCE", "EDUCATION", "ENTERTAINMENT",
    "ENVIRONMENT", "FIFTY", "FOOD & DRINK", "GOOD NEWS", "GREEN",
    "HEALTHY LIVING", "HOME & LIVING", "IMPACT", "LATINO VOICES", "MEDIA",
    "MONEY", "PARENTING", "PARENTS", "POLITICS", "QUEER VOICES", "RELIGION",
    "SCIENCE", "SPORTS", "STYLE", "STYLE & BEAUTY", "TASTE", "TECH",
    "THE WORLDPOST", "TRAVEL", "U.S. NEWS", "WEDDINGS", "WEIRD NEWS",
    "WELLNESS", "WOMEN", "WORLD NEWS", "WORLDPOST",
]
NUM_LABELS = len(LABELS)
LABEL2ID   = {l: i for i, l in enumerate(LABELS)}
ID2LABEL   = {i: l for l, i in LABEL2ID.items()}

MAX_LEN       = 64                       # tokens per sample (headline + short desc.)
TOKENIZER_ID  = "distilbert-base-uncased"
TINY_RANDOM   = "tiny-random"            # test hook: --classifier tiny-random


def load_csv(path: str, subsample: int = 0, seed: int = 0) -> pd.DataFrame:
    """Read a text,label CSV and map labels to the global ids."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    unknown = set(df.label) - set(LABEL2ID)
    if unknown:
        raise ValueError(f"{path}: unknown labels {sorted(unknown)[:5]}")
    if subsample and subsample < len(df):
        df = df.sample(n=subsample, random_state=seed)
    df = df.reset_index(drop=True)
    df["label"] = df.label.map(LABEL2ID).astype(int)
    df["text"]  = df.text.astype(str)
    return df


def get_tokenizer(classifier: str):
    # fast tokenizer is required (word_ids / offsets for word aggregation)
    name = TOKENIZER_ID if classifier == TINY_RANDOM else classifier
    return AutoTokenizer.from_pretrained(name, use_fast=True)


# model
class DistilBertClassifier(nn.Module):
    def __init__(self, num_labels: int = NUM_LABELS,
                 classifier: str = TOKENIZER_ID):
        super().__init__()
        if classifier == TINY_RANDOM:
            # randomly-initialised 2-layer DistilBERT, only for CPU smoke tests
            cfg = DistilBertConfig(vocab_size=30522, dim=32, n_layers=2,
                                   n_heads=2, hidden_dim=64,
                                   max_position_embeddings=128,
                                   num_labels=num_labels)
            torch.manual_seed(0)         # identical init on every party
            self.model = DistilBertForSequenceClassification(cfg)
        else:
            self.model = DistilBertForSequenceClassification.from_pretrained(
                classifier, num_labels=num_labels
            )

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                inputs_embeds=None, output_hidden_states=False):
        return self.model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels,
            inputs_embeds=inputs_embeds,
            output_hidden_states=output_hidden_states,
        )


def get_parameters(m) -> List[np.ndarray]:
    return [p.detach().cpu().numpy() for p in m.state_dict().values()]


def set_parameters(m, parameters: List[np.ndarray]) -> None:
    sd = m.state_dict()
    for (k, _), p in zip(sd.items(), parameters):
        sd[k] = torch.tensor(p, dtype=sd[k].dtype)
    m.load_state_dict(sd, strict=True)


def autocast_ctx(device: torch.device):
    """Mixed precision only on CUDA; plain fp32 elsewhere (CPU / MPS)."""
    return torch.autocast(device_type=device.type,
                          enabled=(device.type == "cuda"))


@torch.no_grad()
def predict_probs(model, input_ids, attention_mask, device, bs: int = 128):
    """Softmax probabilities (N, C) for pre-tokenised inputs."""
    model.eval()
    out = []
    for i in range(0, input_ids.shape[0], bs):
        ids = input_ids[i:i + bs].to(device)
        msk = attention_mask[i:i + bs].to(device)
        with autocast_ctx(device):
            logits = model(ids, attention_mask=msk).logits
        out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    if not out:
        return np.zeros((0, NUM_LABELS), dtype=np.float32)
    return np.vstack(out)


def predict_texts(model, tokenizer, texts: Sequence[str], device) -> np.ndarray:
    if not texts:
        return np.zeros((0, NUM_LABELS), dtype=np.float32)
    enc = tokenizer(list(texts), truncation=True, padding="max_length",
                    max_length=MAX_LEN, return_tensors="pt")
    return predict_probs(model, enc["input_ids"], enc["attention_mask"], device)


# Algorithm 1, line 9: trustworthy model
def select_trustworthy(probs_stack: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """probs_stack: (M, N, C) – model 0 is the global model, 1.. are locals.

    For every sample returns the index of the model that predicts the true label
    and has the highest probability for it; -1 if no model is correct
    (such samples get no feedback). Ties -> lowest index (global first).
    """
    M, N, _ = probs_stack.shape
    preds   = probs_stack.argmax(-1)                       # (M, N)
    p_true  = probs_stack[:, np.arange(N), gold]           # (M, N)
    p_true  = np.where(preds == gold[None, :], p_true, -1.0)
    best    = p_true.argmax(0)
    best[p_true.max(0) < 0] = -1
    return best


# Grad-CAM over tokens
# Small English stop-word list (no NLTK dependency). Stop-words and pure
# punctuation are removed from the *candidates* only; they still count for the
# word positions so that positions refer to the real sentence.
STOPWORDS = set("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor
not now of off on once only or other our ours ourselves out over own s same she
should so some such t than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where
which while who whom why will with would you your yours yourself yourselves
""".split()) | {"says", "said", "new", "via", "also", "one", "get", "us", "re",
                "ll", "ve", "d", "m", "don", "didn", "doesn", "isn", "wasn"}


def norm_word(w: str) -> str:
    """lower-case + strip accents (matches distilbert-base-uncased)."""
    w = unicodedata.normalize("NFD", w.lower())
    return "".join(ch for ch in w if unicodedata.category(ch) != "Mn")


def position_bucket(i: int, n: int) -> str:
    r = i / max(n, 1)
    return "beginning" if r < 1 / 3 else "middle" if r < 2 / 3 else "end"


def words_from_cam(text: str, offsets, word_ids, cam: np.ndarray,
                   top_k: int = 5, agg: str = "sum",
                   drop_stopwords: bool = True) -> Dict:
    """Aggregate token-level Grad-CAM scores to whole words.

    offsets / word_ids : from a fast tokenizer for this single text
                         (special tokens and padding have word_id None and are
                         ignored).
    agg                : 'sum' (default) or 'max' over the WordPiece pieces.
    Returns {"n_words": n, "tokens": [{word, index, position, score}, ...]}
    where index is the 0-based word index among the alphanumeric words of the
    *unpadded, truncated* sentence and position is beginning/middle/end.
    """
    spans: Dict[int, List[int]] = {}
    score: Dict[int, float]     = {}
    for t, wid in enumerate(word_ids):
        if wid is None:                       # [CLS] / [SEP] / [PAD]
            continue
        s, e = offsets[t]
        if wid not in spans:
            spans[wid] = [s, e]
            score[wid] = float(cam[t])
        else:
            spans[wid][0] = min(spans[wid][0], s)
            spans[wid][1] = max(spans[wid][1], e)
            score[wid] = (score[wid] + float(cam[t]) if agg == "sum"
                          else max(score[wid], float(cam[t])))

    words = []                                 # (word, score) in sentence order
    for wid in sorted(spans):
        w = text[spans[wid][0]:spans[wid][1]]
        if re.search(r"[0-9A-Za-zÀ-ɏ]", w):     # skip punctuation
            words.append((w, score[wid]))
    n = len(words)

    cand = {}
    for idx, (w, s) in enumerate(words):
        key = norm_word(w)
        if drop_stopwords and key in STOPWORDS:
            continue
        if s <= 0:                             # ReLU killed it: not important
            continue
        if key not in cand or s > cand[key]["score"]:      # keep best occurrence
            cand[key] = {"word": key, "index": idx,
                         "position": position_bucket(idx, n), "score": s}
    top = sorted(cand.values(), key=lambda d: -d["score"])[:top_k]
    top.sort(key=lambda d: d["index"])         # sentence order for the prompt
    return {"n_words": n, "tokens": top}


def gradcam_batch(model, input_ids, attention_mask, targets, layer: int = -2):
    """Grad-CAM for a batch of sequences, w.r.t. class `targets`.

    A      = hidden states (seq_len x hidden) after transformer layer `layer`
             (hidden_states[0] = embeddings, [-1] = last layer output)
    alpha_c = mean over the real (unpadded) tokens of d logit_y / d A_t,c
    cam_t   = ReLU(sum_c alpha_c * A_t,c)
    Samples in a batch are independent (eval mode), so summing the target
    logits before differentiation gives per-sample gradients.
    """
    model.eval()
    with torch.enable_grad():
        out = model(input_ids, attention_mask=attention_mask,
                    output_hidden_states=True)
        A   = out.hidden_states[layer]                             # (B, T, H)
        sel = out.logits.float().gather(1, targets[:, None]).sum()
        G   = torch.autograd.grad(sel, A)[0]
    m     = attention_mask.unsqueeze(-1).to(G.dtype)
    alpha = (G * m).sum(1) / m.sum(1).clamp(min=1)                 # (B, H)
    cam   = torch.relu((A.detach() * alpha[:, None, :]).sum(-1)) * attention_mask
    return cam.float().cpu().numpy()


def gradcam_words(model, tokenizer, texts: Sequence[str], targets: Sequence[int],
                  device, layer: int = -2, top_k: int = 5, agg: str = "sum",
                  drop_stopwords: bool = True, bs: int = 32) -> List[Dict]:
    res = []
    for i in range(0, len(texts), bs):
        chunk = list(texts[i:i + bs])
        enc = tokenizer(chunk, truncation=True, padding="max_length",
                        max_length=MAX_LEN, return_offsets_mapping=True,
                        return_tensors="pt")
        tgt = torch.tensor(list(targets[i:i + bs]), device=device)
        cam = gradcam_batch(model, enc["input_ids"].to(device),
                            enc["attention_mask"].to(device), tgt, layer)
        for b, txt in enumerate(chunk):
            res.append(words_from_cam(
                txt, enc["offset_mapping"][b].tolist(), enc.word_ids(b), cam[b],
                top_k=top_k, agg=agg, drop_stopwords=drop_stopwords))
    return res


# validation helpers used by the client (paper §3.3)
def contains_all_words(text: str, words: Sequence[str]) -> bool:
    """case-insensitive whole-word match for every important token."""
    t = norm_word(text)
    return all(re.search(r"(?<![0-9a-z])" + re.escape(norm_word(w)) +
                         r"(?![0-9a-z])", t) for w in words)


def dedup_key(text: str) -> str:
    return re.sub(r"\s+", " ", norm_word(text)).strip()


MODEL_ID = "google/gemma-2b-it"   # generator G of Algorithm 2 (Section 3.3)

# Generator G (Algorithm 2 line 7)
# Predefined prompt templates (Section 3.3 i). The feedback version embeds every
# important token and its position in the server sentence; the no-feedback baseline
# only names the category.
POS_TEXT = {"beginning": "near the beginning", "middle": "in the middle",
            "end": "near the end"}
PROMPT_FEEDBACK = (
    "Write one realistic news headline followed by a one-sentence short description "
    "(20 to 40 words in total) for the news category \"{label}\". "
    "The text must contain all of these words: {words}. "
    "Output only the headline and the description, nothing else.")
PROMPT_NO_FEEDBACK = (
    "Write one realistic news headline followed by a one-sentence short description "
    "(20 to 40 words in total) for the news category \"{label}\". "
    "Output only the headline and the description, nothing else.")


def build_prompt(fb: Dict[str, Any] = None, label_name: str = None) -> str:
    if fb is None:
        return PROMPT_NO_FEEDBACK.format(label=label_name.title())
    words = ", ".join(f"\"{t['word']}\" ({POS_TEXT.get(t['position'], t['position'])})"
                      for t in sorted(fb["tokens"], key=lambda t: t["index"]))
    return PROMPT_FEEDBACK.format(label=fb["label_name"].title(), words=words)


def clean_generation(txt: str) -> str:
    """Strip chat/markdown artefacts and join headline + description into one line."""
    txt = re.sub(r"\*+|#+|`+", " ", txt)
    txt = re.sub(r"(?im)^\s*(headline|title|short description|description)\s*:\s*", "", txt)
    txt = " ".join(l.strip().strip("\"'") for l in txt.splitlines() if l.strip())
    # drop meta sentences some generators append ("The description was kept within the 20-40 words.")
    txt = re.sub(r"[^.!?]*\b(20\s*(-|to)\s*40|word count|words? in total|this headline|the description (was|is) kept)\b[^.!?]*[.!?]?",
                 " ", txt, flags=re.I)
    return re.sub(r"\s+", " ", txt).strip()
