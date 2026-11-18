# Tabular track: SHAP feedback + TVAE generation

Federated learning with [Flower](https://flower.ai/) on a customer-churn task:

- The **server** aggregates the client models (FedAvg) and watches the global model on its own data. When the model
  stops improving, it sends every client **SHAP feedback**: rows from its validation half where only the
  *key features* (by SHAP) are kept and every other feature is hidden (NaN), plus their label.
- The **clients** never train on that feedback. They use it to *choose* rows from a local **TVAE** generator: for each
  feedback row they keep the generated rows of the same label that are most similar on the key features. Each round
  trains on the client's own data plus those generated rows.

The server's data never leaves the server as raw rows, and the generator is fitted on client data only.

---

## Data

Customer churn, 37 features (14 numeric, standardized with the clients' pooled statistics; 5 categorical,
one-hot encoded) and the label `Exited` (1 = the customer left).

| Shard | Rows | Churn | What it holds |
| --- | ---: | ---: | --- |
| `dataset/server/test_server.csv` | 6,000 | 16.1 % | every kind of customer, natural distribution |
| `dataset/client/train1.csv` | 900 | 2.0 % | only very active customers (≥ 60 transactions) |
| `dataset/client/train2.csv` | 500 | 6.0 % | only customers younger than 45 |
| `dataset/client/train3.csv` | 400 | 10.0 % | only high-income customers (≥ $60K) |
| `dataset/client/train4.csv` | 500 | 4.0 % | only women |
| `dataset/client/train5.csv` | 200 | 15.0 % | very little data |

The shards are skewed three ways at once:

- **Missing customers:** no client holds a single **low-transaction customer** (fewer than 50 transactions in the last
  12 months). They are 29 % of the server's data and the group that churns most.
- **Label skew:** clients have 2–15 % churners (5.5 % pooled) against 16.1 % on the server.
- **Size and feature skew:** 200–900 rows per client, each also limited to one kind of customer.

The server set is 59 % of all rows and shares no row with any client.

<p align="center">
  <img src="assets/dataset_distribution.png" width="760" alt="Left: label counts per shard. Right: share of low-transaction customers, 29 % on the server and 0 % on every client.">
</p>

`dataset/server/test_server_groups.csv` is row-aligned with `test_server.csv` and marks every server row as
`missing` (a low-transaction customer, a kind no client holds) or `seen`, so test accuracy can be reported per group.
`dataset/client/train_total.csv` pools the five client shards; it is what the generator is fitted on.
`scripts/make_split.py` rebuilds every file from the raw table in `dataset/churners_raw/`.

---

## How it works

**Server: validation and test.** `test_server.csv` is split 50/50 (stratified, by `--seed`):

| Half | Used for |
| --- | --- |
| **validation** (3,000 rows) | deciding when to send feedback, choosing the feedback rows, computing SHAP |
| **test** (3,000 rows) | reporting only, never used for a decision and never sent |

**When feedback is sent.** Rounds 1–2 are plain FedAvg. From round 3, if the best validation accuracy of the last 3
rounds does not beat the best before them by `--plateau-delta` (0.01), the server sends feedback with the next round.
If the model improves again, feedback stops until the next plateau.

**What feedback contains.** For each client, the server:

1. takes 1,000 random validation rows in the validation label ratio (`--feedback stratified`, the default; see
   *Results* for `weakregion`);
2. runs SHAP (DeepExplainer) on that client's own local model;
3. keeps per row the features with |SHAP| ≥ 0.05, at most 10 of the 37, and replaces every other feature with NaN;
4. sends those masked rows with their labels.

**What the client does with it** (`--mode ours`):

1. samples candidate rows from its TVAE generator in the label ratio of the feedback (`--gen-labels cond`);
2. for each feedback row, keeps the candidates with the same label that are most cosine-similar on that row's
   kept features (`--filter masked --select topk`);
3. trains on its own data plus 50 % of its size in those generated rows (`--gen-ratio`). The generated rows are
   replaced every round, never piled up, and the feedback rows themselves are never trained on.

**Baselines.**

- `--mode fedavg`: local data only.
- `--mode gen` (DataGen): local data plus *random* rows from the same generator (10 % of the local size), with no
  feedback.

---

## Project structure

```
tabular/
├── server_tabular.py          # FedAvg, validation/test split, plateau detection, SHAP feedback
├── client_tabular.py          # local training, feedback-guided TVAE sampling and selection
├── dataset/
│   ├── churners_raw/          # BankChurners.csv: the raw table every shard is built from
│   ├── server/                # test_server.csv, test_server_groups.csv
│   └── client/                # train1..5.csv, train_total.csv
├── models/
│   └── tvae_gen.pkl           # TVAE generator fitted on dataset/client/train_total.csv, shared by every client
├── scripts/
│   ├── run_one.sh             # one run: 1 server + 5 clients
│   ├── run_experiments.sh     # FedAvg, DataGen and Ours for every seed
│   ├── summarize.py           # test accuracy table + paired t-test
│   ├── plot_results.py        # assets/results_accuracy.png
│   ├── make_split.py          # rebuild dataset/ from the raw table
│   ├── train_generator.py     # fit a TVAE generator
│   └── plot_distribution.py   # assets/dataset_distribution.png
├── assets/
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/CaoDien2003/flgenai.git
cd flgenai/tabular
conda create -n flgenai-tabular python=3.10 -y
conda activate flgenai-tabular
pip install -r requirements.txt
```

> Requires Python 3.8–3.11 (verified on 3.10). `torch==2.2.2` has no wheel for Python ≥ 3.12.

---

## How to run

All commands run from `tabular/`.

### Every experiment

```bash
scripts/run_experiments.sh 3 "1 2 3"     # FedAvg, DataGen, Ours x seeds 1-3, 3 runs in parallel
python scripts/summarize.py              # test accuracy per seed, mean, paired t-test
python scripts/plot_results.py           # assets/results_accuracy.png
```

Each run is 30 rounds × 50 local epochs and writes to `logs/<mode>_s<seed>/`. Set `PYTHON=/path/to/python` if
`python` is not the environment's interpreter.

### One run by hand

```bash
# terminal 1: server
python server_tabular.py --mode ours --seed 1 --address 127.0.0.1:9000 --log-dir logs/ours_s1 \
    --group-csv dataset/server/test_server_groups.csv

# terminals 2-6: one client per shard (same --mode, --address and --log-dir as the server)
python client_tabular.py --client-id client1 --train-csv dataset/client/train1.csv --mode ours \
    --address 127.0.0.1:9000 --log-dir logs/ours_s1
# ... client2 .. client5 with train2.csv .. train5.csv
```

The server waits for 5 clients. `--client-id` must be unique per client.

### Main options

| Script | Option | Default | Meaning |
| --- | --- | --- | --- |
| both | `--mode` | `ours` | `fedavg`, `gen` (DataGen) or `ours` |
| both | `--seed` | `1` | server: validation/test split; client: training |
| server | `--rounds` | `30` | FL rounds |
| server | `--feedback` | `stratified` | which validation rows become feedback (`stratified`, `weakregion`, `majority`, `fixable`) |
| server | `--plateau-delta` | `0.01` | minimum validation-accuracy gain that counts as improving |
| server | `--group-csv` | none | also log test accuracy per group |
| client | `--gen-model` | `models/tvae_gen.pkl` | TVAE generator |
| client | `--gen-ratio` | `0.5` ours, `0.1` gen | generated rows per round = ratio × local size (≤ 1.0) |
| client | `--epochs` | `50` | local epochs per round |
| client | `--filter`, `--select`, `--gen-labels` | `masked`, `topk`, `cond` | how generated rows are matched to feedback |
| client | `--restored` | off | also train on the feedback rows, missing features filled by the generator |

SHAP threshold (0.05), the number of kept features (10) and the feedback size (1,000 rows) are in `CONFIG` in
`server_tabular.py`.

### Rebuild the data or the generators

```bash
python scripts/make_split.py           # dataset/churners_raw/BankChurners.csv -> dataset/server, dataset/client
python scripts/train_generator.py                                # writes models/tvae_gen.pkl
python scripts/plot_distribution.py
```

---

## Results

5 clients, 30 rounds × 50 local epochs, seeds 1–3, one generator (`models/tvae_gen.pkl`, client data only) for every
run. Test accuracy is the mean of the last 10 rounds on the server's test half. Every setting was chosen on the
server's **validation** accuracy, never on the test half: generated rows per round = 50 % of the client's size for
Ours and 10 % for DataGen, the best of a 10 / 25 / 50 / 75 / 100 % sweep for each.

| Method | Test accuracy | Seed 1 | Seed 2 | Seed 3 | Customers no client holds |
| --- | ---: | ---: | ---: | ---: | ---: |
| FedAvg | 0.874 | 0.874 | 0.877 | 0.872 | 0.693 |
| DataGen (random generated rows) | 0.877 | 0.877 | 0.876 | 0.877 | 0.711 |
| **Ours (SHAP feedback)** | **0.886** | **0.886** | **0.889** | **0.884** | **0.751** |

Always predicting "stay" scores 0.839.

- Ours vs FedAvg: **+0.012** (paired t-test p < 0.001, better on 3/3 seeds).
- Ours vs DataGen: **+0.010** (p = 0.02, 3/3 seeds).
- DataGen vs FedAvg: +0.002 (p = 0.22): random rows from a generator that has only seen client data barely help.

The gain is on the customers the clients lack: on low-transaction customers test accuracy goes from 0.693 to 0.751,
while on the customers the clients already hold all three methods stay at ≈ 0.94–0.95.

<p align="center">
  <img src="assets/results_accuracy.png" width="900" alt="Left: test accuracy per round, Ours above DataGen and FedAvg from round 7 on. Right: last-10-round test accuracy, overall 0.874 / 0.877 / 0.886 and on customers no client holds 0.693 / 0.711 / 0.751.">
</p>

**More generated rows do not help.** In the ratio sweep, Ours moved by at most 0.003 test accuracy between 10 % and
50 % and dropped slightly at 75–100 %; DataGen got slightly worse the more random rows it added. What counts is
choosing the right rows, not how many.

**Feedback variants.** `--feedback weakregion` (more feedback rows from the validation regions where the client's
model errs most, drawn at random inside each region) scored the same as `stratified`: validation 0.896 vs 0.898,
test 0.890 vs 0.886, neither difference significant (p = 0.5 / 0.3). `stratified` stays the default, picked on
validation accuracy. Feedback made only of misclassified rows is not offered: those rows' labels contradict their
features, and generating around them teaches the model the inverted relation.

---

## Logs and output

Everything a run produces lives under its `--log-dir`:

| Path | Content |
| --- | --- |
| `summary_log.csv` | one row per round (round 0 = initial weights): validation and test accuracy, precision, recall, F1, AUC, confusion matrix, F1-tuned threshold metrics, per-group test accuracy (`test_grp_*`), each client's local model on the test half (`local_<client>_test_*`) |
| `summary_time.csv` | per-round wall clock: round, aggregation and feedback time |
| `server_config.json` | the server `CONFIG` of that run |
| `feedback_logs/feedback_round_<N>_client_<id>.json` | the masked feedback sent to that client |
| `clients/<client-id>/log_<timestamp>.txt` | client log: feedback size, generated rows per round, training loss |

---

## Troubleshooting

- **`ModuleNotFoundError` while loading a generator `.pkl`:** the installed `sdv` must match the version the pickle was
  fitted with. `requirements.txt` pins `sdv==1.22.1`; check with `pip show sdv`. Alternatively refit the generators
  with `scripts/train_generator.py`.
- **`ValueError: ... is not a known BitGenerator module`:** a numpy ≥ 2.0 random state inside a pickle while
  `torch==2.2.2` needs numpy < 2. `load_generator()` in `client_tabular.py` handles it; do not replace it with a
  plain `pickle.load()`.
- **`FileNotFoundError` on a CSV:** run from inside `tabular/`. Paths are relative to it.
- **A client is `Killed` with no traceback:** the Linux OOM killer. TVAE is memory-hungry; run fewer runs in
  parallel, or on WSL2 raise `memory=` in `%UserProfile%\.wslconfig`.
- **`Address already in use`:** another run holds the port. Give every parallel run its own `--address` port.

---

## Credits

- [Flower](https://flower.ai): federated learning framework
- [SHAP](https://github.com/shap/shap): model interpretability
- [SDV](https://docs.sdv.dev/sdv): synthetic data generation (TVAE)

---

## Contact

- **Email**: nguyencaodien2003@gmail.com
- **GitHub**: [CaoDien2003](https://github.com/CaoDien2003)
