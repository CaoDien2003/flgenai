<p align="center">
  <img src="docs/assets/logo-256.png" width="88" alt="School of Information Technology, Tan Tao University">
</p>

# Domain Adaptation of Federated Learning by Data Generation and Server Feedback

[![Paper](https://img.shields.io/badge/Paper-MIWAI%202025-2f4f7f)](https://doi.org/10.1007/978-981-95-4960-3_22)
[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--981--95--4960--3__22-9a6f2a)](https://doi.org/10.1007/978-981-95-4960-3_22)
[![Project page](https://img.shields.io/badge/Project-page-2b6a4d)](https://caodien2003.github.io/flgenai/)
[![Flower](https://img.shields.io/badge/Flower-1.8.0-blue)](https://flower.ai/)

Reference implementation of **"Domain Adaptation of Federated Learning by Data Generation and Server Feedback"**, published in *MIWAI 2025* (LNAI 16354, pp. 272–283, Springer Nature Singapore).

📄 **[Paper](https://doi.org/10.1007/978-981-95-4960-3_22)** &nbsp;·&nbsp; 🌐 **[Project page](https://caodien2003.github.io/flgenai/)**

Phuong-Anh Vu¹, Kim-Tinh Phan¹, Cao-Dien Nguyen¹, Tien-Dung Cao¹ ✉, Le Trieu Phong², Ngoc-Thai Nguyen³
<sub>¹ Tan Tao University · ² NICT, Tokyo · ³ Viettel Solutions</sub>

---

## Overview

In federated learning, the server often holds a test set that represents the **target domain**, while clients train on local data drawn from somewhere else. That gap — domain shift — is what degrades the global model.

This framework closes it with a feedback loop that never moves raw data:

1. **The server analyses the shift.** It aggregates the client models (FedAvg), evaluates all of them on its target test set, and, for each test sample, picks the model that predicts the correct label with the highest confidence.
2. **It distils lightweight feedback.** From that model it computes a **Grad-CAM** or **SHAP** attribution and keeps only the *top-k* most important features plus the label — a statistical summary, not a sample.
3. **It targets each client's own errors.** For every client, the server sends back the feedback for the *top-m* samples that client misclassified most confidently.
4. **Clients generate data from the feedback.** The important features are written into a noisy input at their recorded positions and passed through a generative model — TVAE for tabular, a diffusion model for images, an LLM for text. Local training then runs on real + synthetic data.

Feedback is not produced every round. It is triggered once enough rounds have passed, once client models start overfitting locally, or once the global model's accuracy on the server test set plateaus or drops.

<p align="center">
  <img src="docs/assets/text_result.png" width="620" alt="Accuracy over 100 rounds on the News Category dataset: our method rises to ~0.8 while all baselines stay near 0.6.">
  <br>
  <sub><b>Text (News Category, 42 classes).</b> FedAvg, FedCOG and generation-without-feedback plateau near 0.6; feedback-guided generation keeps climbing to ≈ 0.8.</sub>
</p>

---

## What's in this repository

| Track | Feedback signal | Generator | Model | Status |
| --- | --- | --- | --- | --- |
| [`tabular/`](tabular/) | SHAP | TVAE (SDV) | 5-layer MLP | ✅ included |
| [`text/`](text/) | Grad-CAM over tokens | Gemma-2B-it | DistilBERT | ✅ included |
| [`image/`](image/) | Grad-CAM | Diffusion (DDPM) | ResNet-18 | ✅ included |

> The CIFAR-10 experiment from Section 3.2 of the paper is reported in the results below but its code is not part of this repository.

```
.
├── docs/                     # GitHub Pages project page
│   ├── index.html
│   └── assets/
├── tabular/                  # SHAP feedback + TVAE generation
│   ├── server_tabular.py     # FedAvg, validation/test split, per-client plateau detection, SHAP feedback (Algorithm 1)
│   ├── client_tabular.py     # local training, feedback-guided TVAE sampling + selection
│   ├── dataset/server/       # server set (validation + test halves)
│   ├── dataset/client/       # 5 non-IID client shards
│   ├── models/               # TVAE generators fitted on client data only
│   ├── scripts/              # run, summarize, rebuild data / generators
│   └── README.md             # full setup, config and troubleshooting guide
└── text/                     # Grad-CAM feedback + Gemma generation
    ├── data/                 # server test set, 5 non-IID client shards, s1.py (server) + c1.py (all 5 clients)
    ├── scripts/              # run one configuration or all three, plot results
    ├── server_textdata.py    # older one-client-per-process server (multi-machine / Colab)
    ├── client_textdata.py    # older single client: DistilBERT training + headline generation
    └── README.md
```

---

## Quickstart

### Tabular — Customer Churn

```bash
cd tabular
conda create -n flgenai-tabular python=3.10 -y && conda activate flgenai-tabular
pip install -r requirements.txt

scripts/run_experiments.sh 3 "1 2 3"   # FedAvg, DataGen and Ours, seeds 1-3
python scripts/summarize.py            # test accuracy table + paired t-test
```

Or by hand: `python server_tabular.py --mode ours --log-dir logs/ours_s1` in one terminal and
`python client_tabular.py --client-id client1 --train-csv dataset/client/train1.csv --log-dir logs/ours_s1` once per
client shard. Requires Python 3.8–3.11 — `torch==2.2.2` has no wheel for 3.12. See [`tabular/README.md`](tabular/README.md) for every option, the log layout, and troubleshooting.

### Text — News Category

```bash
cd text
python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt
echo 'HF_TOKEN=hf_xxx' > .env          # Gemma is gated: accept its licence on Hugging Face first

scripts/run_experiments.sh 1 100       # Ours, DataGen without feedback and FedAvg, 100 rounds each
python scripts/plot_results.py         # accuracy per round + summary table
```

`data/s1.py` (server) and `data/c1.py` (all 5 clients in one process) do the work; `scripts/run_one.sh <mode> <port>`
runs a single configuration and resumes it when started again. The older scripts `server_textdata.py` /
`client_textdata.py` (paths set at the top of each file) remain for multi-machine or Colab runs. Details in
[`text/README.md`](text/README.md).

---

## Results

### Tabular — Customer Churn, 30 rounds

Feedback and generation as in Algorithms 1 and 2 of the paper; each client gets feedback on its own, only while its
local model is not improving on the server's validation half. Test accuracy on the server's held-out test half of
the best global model, the round picked on the validation half, mean of 3 seeds. The test half is never used for a
decision or sent. The generator is fitted on client data only.

| Method | Accuracy | Precision | Recall | F1 | Paper (accuracy) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **DataGen with Feedback (ours)** | **0.920** | **0.803** | **0.670** | **0.729** | 0.928 |
| FedAvg without DataGen | 0.878 | 0.654 | 0.512 | 0.574 | 0.832 |
| DataGen without Feedback | 0.874 | 0.626 | 0.537 | 0.577 | 0.824 |
| Centralized Training | 0.901 | 0.705 | 0.663 | 0.683 | 0.843 |

Ours reaches the paper's accuracy (0.920 vs 0.928) with the same ranking (Ours > Centralized > FedAvg > DataGen),
and is better than both baselines on every seed (vs FedAvg +0.042, p = 0.03; vs DataGen +0.046, p = 0.02). The gain
is mostly on the customers the clients lack (0.708 → 0.822); generated rows without feedback do not help. The
baselines are higher than in the paper on this split, and Ours has a lower recall (0.67 vs 0.91). Each client's
feedback is split half per label, which keeps the global model stable: the last round's model scores 0.912 against
FedAvg's 0.872 (details in [`tabular/README.md`](tabular/README.md)).

<p align="center">
  <img src="tabular/assets/results_accuracy.png" width="900" alt="Left: test accuracy per round of all four methods; centralized training (50 epochs per round on the pooled client data) stays near 0.89, Ours rises above it from about round 13. Right: best-validation model test accuracy of FedAvg / DataGen / Ours / Centralized, overall 0.878 / 0.874 / 0.920 / 0.901 and on customers no client holds 0.708 / 0.708 / 0.822 / 0.768.">
</p>

### Image — CIFAR-10, 50 rounds

Ten non-IID subsets, one held out as the target set per run. Accuracy of our method — consistently above FedCOG, generation-without-feedback, and FedAvg:

| Target set 1 | Target set 5 | Target set 10 |
| ---: | ---: | ---: |
| **92.6%** | **91.1%** | **94.3%** |

### Text — News Category, 100 rounds

Baselines plateau near **0.6**; feedback-guided generation reaches ≈ **0.8** (figure above).

### Running time

| Track | Feedback cost | Generation cost | Notes |
| --- | --- | --- | --- |
| Tabular | ≈ 3 s per round (5 clients) | — | 30-round run (1 server + 5 clients, CPU, 3 runs in parallel on 24 cores): ≈ 1.5 min FedAvg, ≈ 5 min ours |
| CIFAR-10 | ≈ 80 s / client | up to 900 s | 200 images per class; generation fires in ~16–18 of 50 rounds |
| Text | ≈ 2 h (Grad-CAM) | ≈ 5 h / 2,500 samples | vs. 1.5 h without feedback; FedAvg round ≈ 743 s, FedCOG ≈ 1,260 s |

---

## Data

Both tracks ship pre-split non-IID shards — one server test set (the target domain) and five client shards.

| Shard | Tabular (rows) | Text (rows) |
| --- | ---: | ---: |
| Server set | 6,000 | 10,979 |
| Client 1 | 900 | 48,740 |
| Client 2 | 500 | 69,641 |
| Client 3 | 400 | 31,426 |
| Client 4 | 500 | 28,196 |
| Client 5 | 200 | 20,517 |

Tabular shards have 37 features + the `Exited` label. The server holds every kind of customer (16.1 % churn); each
client holds only one kind (very active / under 45 / high income / women / very little data) with 2–15 % churn, and
no client holds a single low-transaction customer, 29 % of the server's data. Text shards come from the [News Category](https://www.kaggle.com/datasets/rmisra/news-category-dataset) dataset, Dirichlet-partitioned with β = 0.05 so each shard has a different set of dominant categories across the 42 classes.

<p align="center">
  <img src="docs/assets/tabular_distribution.png" width="760" alt="Left: label counts across the server set and the five tabular client shards. Right: share of low-transaction customers, 29 % on the server and 0 % on every client.">
  <br>
  <sub>Tabular shards — uneven in size and class balance, and missing a whole kind of customer.</sub>
</p>

---

## Privacy

- **No client data is shared.** Clients exchange only model weights; their local data never leaves them, and synthetic data is generated locally.
- **Feedback is an abstraction, not a sample** — masked SHAP features (tabular) or salient token–position pairs (text), where positions are coarse (`beginning` / `middle` / `end`).
- **Tabular: the server's data never leaves as raw rows.** The only server information a client receives is the
  feedback — validation rows with only the SHAP key features kept (at most 10 of 37, the rest hidden) and their label.
  Clients never train on it; they only use it to choose generated rows. The generator is fitted on client data only,
  and the server's test half is never used for a decision or sent.

The paper notes differential privacy as future work for putting quantifiable guarantees on the feedback signal.

---

## Citation

```bibtex
@inproceedings{vu2026domain,
  author    = {Vu, Phuong-Anh and Phan, Kim-Tinh and Nguyen, Cao-Dien and
               Cao, Tien-Dung and Phong, Le Trieu and Nguyen, Ngoc-Thai},
  title     = {Domain Adaptation of Federated Learning by Data Generation
               and Server Feedback},
  booktitle = {Multi-disciplinary International Conference on Artificial
               Intelligence (MIWAI 2025)},
  series    = {Lecture Notes in Artificial Intelligence},
  volume    = {16354},
  pages     = {272--283},
  publisher = {Springer Nature Singapore},
  year      = {2026},
  doi       = {10.1007/978-981-95-4960-3_22}
}
```

---

## Acknowledgements

This research is supported by the Tan Tao University (TTU) Foundation for Science and Technology Development under Grant No. TTU.RS.25.102.003. The work of L. T. Phong is supported in part by the JST CREST Grant JPMJCR21M1, Japan.

Built with [Flower](https://flower.ai/), [SHAP](https://github.com/shap/shap), [SDV](https://docs.sdv.dev/sdv), [DistilBERT](https://huggingface.co/docs/transformers/en/model_doc/distilbert) and [Gemma](https://huggingface.co/docs/transformers/en/model_doc/gemma).

## Contact

- Tien-Dung Cao (corresponding author) — dung.cao@ttu.edu.vn
