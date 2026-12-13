# Tabular track: SHAP feedback + TVAE generation

Federated learning with [Flower](https://flower.ai/) on a customer-churn task:

The feedback and the data generation follow Algorithms 1 and 2 of the paper; when to send feedback is decided for
each client on its own:

- The **server** aggregates all client models (FedAvg) and watches every client's own local model on its validation
  data. A client whose model is still improving keeps training on its own data. A client whose model stopped
  improving gets **SHAP feedback** on the server samples *it* got most confidently wrong: only the top-k features (by
  SHAP, from the model that gets the sample right with the highest confidence) are kept, every other feature is
  hidden (NaN), plus the label.
- The **clients** never train on that feedback. They write its feature values into rows from a local **TVAE**
  generator and train on their own data plus those generated rows.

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
| **validation** (3,000 rows) | plays the paper's server set D^t: deciding when to send feedback, building it, picking the reported round |
| **test** (3,000 rows) | reporting only, never used for a decision and never sent |

**Aggregation.** FedAvg over all 5 clients, every round.

**When feedback is sent: for each client on its own.** Every round the server scores each client's **own local
model** (the weights it sent, before averaging) on the validation half. From round 3, a client is *not improving*
when the best validation accuracy of its last 3 rounds does not beat its best before them by `--plateau-delta` (0.01)
(a plateau or a drop).

- A client that is still improving keeps training on its own data, with no feedback.
- A client that stopped improving gets feedback with the next round; its feedback stops once it improves again.
- One client's decision does not depend on the others: in the same round one client can get feedback while another
  does not. A client's history starts at round 1, so the earliest feedback is for round 5.

The global model's own plateau is only logged (`plateau`). `summary_log.csv` records the decision every round:
`local_<client>_val_accuracy`, `fb_next_<client>` (1 = that client gets feedback next round) and `feedback_clients`.

**What feedback contains** (Algorithm 1). The server:

1. lets every local model and the global model predict every validation sample;
2. for each sample, picks **W_d**: the model that predicts the correct label with the highest probability (a sample no
   model gets right cannot be feedback);
3. for each client that gets feedback, takes the samples that client misclassifies, sorted by the probability it gave
   its wrong answer, and keeps the **top-m**, where m is the number of rows that client generates from feedback (N
   below, reported by the client), so every feedback sample yields exactly one generated row. The m are split
   **half per label**: the m/2 most confident mistakes on churners and the m/2 on stayers,
   a label with fewer mistakes than m/2 being repeated (see *Label mix of the feedback* below for why);
4. runs SHAP (DeepExplainer, 100 validation rows as background) of each sample's W_d and keeps the **top-k** features
   by |SHAP| (`--top-k`, 10 of 37); every other feature becomes NaN;
5. sends each of those clients its own masked samples with their labels.

W_d is chosen among all local models and the global model, whether or not their clients get feedback that round.

**What the client does with it** (Algorithm 2, `--mode ours`). It generates N = 100 % of its size (`--gen-ratio`
1.0) rows, going through the feedback elements in turn (more than once only when the server had fewer than N). For each element (x̄ = the kept feature values, p = their columns,
y = the label):

1. the generator decodes noise for label y (3 TVAE samples of label y per row to generate) and the sample closest to
   x̄ on the columns p is taken as the noisy input x̂;
2. x̄ is written into x̂ at the columns p;
3. the row, labelled y, is added to the training data.

SDV's fitted TVAE keeps only its decoder, so x̂ cannot be passed through the generator again after the overwrite;
drawing the closest decoded sample first and then overwriting is the equivalent the library allows. The client
trains on its own data plus those rows; they are replaced every round, never piled up, and the feedback rows
themselves are never trained on.

**Baselines.**

- `--mode fedavg`: local data only.
- `--mode gen` (DataGen): local data plus TVAE rows of the local minority label (10 % of the local size), with no
  feedback.

---

## Project structure

```
tabular/
├── server_tabular.py          # FedAvg, validation/test split, per-client plateau detection, SHAP feedback (Algorithm 1)
├── client_tabular.py          # local training, data generation from feedback (Algorithm 2)
├── dataset/
│   ├── churners_raw/          # BankChurners.csv: the raw table every shard is built from
│   ├── server/                # test_server.csv, test_server_groups.csv
│   └── client/                # train1..5.csv, train_total.csv
├── models/
│   └── tvae_gen.pkl           # TVAE generator fitted on dataset/client/train_total.csv, shared by every client
├── scripts/
│   ├── run_one.sh             # one run: 1 server + 5 clients
│   ├── run_experiments.sh     # FedAvg, DataGen and Ours for every seed
│   ├── centralized.py         # centralized baseline: same MLP on all client data pooled, 30 rounds x 50 epochs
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
for s in 1 2 3; do python scripts/centralized.py --seed $s & done; wait   # centralized baseline -> logs/centralized_s<seed>/
python scripts/summarize.py              # test accuracy per seed, mean, paired t-test (--pick best-val|final|best-test)
python scripts/plot_results.py           # assets/results_accuracy.png (all 4 methods)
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
| server | `--top-k` | `10` | features kept per feedback sample (paper: k) |
| server | `--plateau-delta` | `0.01` | minimum validation-accuracy gain of a client's local model that counts as improving |
| server | `--group-csv` | none | also log test accuracy per group |
| client | `--gen-model` | `models/tvae_gen.pkl` | TVAE generator |
| client | `--gen-ratio` | `1.0` ours, `0.1` gen | generated rows per round = ratio × local size (ours: also the number of feedback samples m) |
| client | `--epochs` | `50` | local epochs per round |

The plateau window (3 rounds), the first round feedback can be sent (3) and the SHAP background size (100) are in
`CONFIG` in `server_tabular.py`.

### Rebuild the data or the generators

```bash
python scripts/make_split.py           # dataset/churners_raw/BankChurners.csv -> dataset/server, dataset/client
python scripts/train_generator.py                                # writes models/tvae_gen.pkl
python scripts/plot_distribution.py
```

---

## Results

5 clients, 30 rounds × 50 local epochs, seeds 1–3, one generator (`models/tvae_gen.pkl`, client data only) for every
run, feedback as in Algorithms 1 and 2 (top-k = 10, m = N, half per label), sent to each client on its own when its local model
stops improving. Generated rows per round: 100 % of the client's size for Ours (picked in the sweep below), 10 % for
DataGen.

**Reported number: the best global model, picked on validation.** For every run, the round whose global model has
the best **validation** accuracy is picked, and that model's **test** accuracy is reported. The test half never
takes part in the choice, so the number is not inflated by picking a lucky round on the data it is scored on.

| Method | Accuracy | Seed 1 | Seed 2 | Seed 3 | Precision | Recall | F1 | Customers no client holds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ours (SHAP feedback)** | **0.920** | **0.925** | **0.915** | **0.921** | **0.803** | **0.670** | **0.729** | **0.822** |
| FedAvg | 0.878 | 0.875 | 0.888 | 0.872 | 0.654 | 0.512 | 0.574 | 0.708 |
| DataGen (generated rows, no feedback) | 0.874 | 0.869 | 0.879 | 0.875 | 0.626 | 0.537 | 0.577 | 0.708 |
| Centralized (all client data pooled, same MLP, 30 rounds × 50 epochs) | 0.901 | 0.898 | 0.900 | 0.906 | 0.705 | 0.663 | 0.683 | 0.768 |

Precision, recall and F1 are for the churn class. Always predicting "stay" scores 0.839.

- Ours vs FedAvg: **+0.042** (paired t-test p = 0.03, better on 3/3 seeds).
- Ours vs DataGen: **+0.046** (p = 0.02, 3/3 seeds).
- DataGen vs FedAvg: −0.004 (p = 0.41): generated rows without feedback do not help.
- Ours vs Centralized: **+0.019** (p = 0.04, 3/3 seeds). Ours is above centralized training on the pooled client
  data: the server's test data differ in distribution from the client data, and feedback drawn from the server's
  validation half moves the model toward it.

The gain is mostly on the customers the clients lack: on low-transaction customers test accuracy goes from 0.708
(FedAvg) to 0.822 (centralized 0.768), and on the customers the clients already hold it also rises a little (0.948 → 0.961). Writing the
feedback's feature values into the generated rows is what carries them: the generator alone, fitted on client data
only, never produces a low-transaction customer (0 of 20,000 samples).

Runs are not bit-for-bit repeatable (5 clients and 9 runs in parallel, so the client order differs): an earlier run of
the same code gave 0.925 for Ours, and the baselines moved by up to ±0.006.

### Compared with the paper

The paper's tabular table (Bank Customer Churn, 30 rounds) next to this reproduction on `tabular/dataset`:

| Method | Accuracy (paper / here) | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| **Ours** | **0.928 / 0.920** | 0.777 / 0.803 | 0.907 / 0.670 | 0.837 / 0.729 |
| FedAvg without DataGen | 0.832 / 0.878 | 0.607 / 0.654 | 0.496 / 0.512 | 0.546 / 0.574 |
| DataGen without Feedback | 0.824 / 0.874 | 0.580 / 0.626 | 0.498 / 0.537 | 0.536 / 0.577 |
| Centralized Training | 0.843 / 0.901 | 0.448 / 0.705 | 0.673 / 0.663 | 0.538 / 0.683 |

- **The same:** Ours reaches the paper's accuracy (0.920 vs 0.928); the ranking is the same (Ours > Centralized >
  FedAvg > DataGen); Ours beats centralized training, and DataGen without feedback is below FedAvg, as in the paper.
- **Different:** the baselines here are 0.04–0.06 higher, so the gain over FedAvg is +0.042 instead of +0.096 (the
  client/server split of `tabular/dataset` is not the paper's). Ours has a higher precision but a lower recall
  (0.67 vs 0.91), hence a lower F1: it keeps the 0.5 threshold and balanced feedback labels, so it predicts churn more
  cautiously than the paper's model.

<p align="center">
  <img src="assets/results_accuracy.png" width="900" alt="Left: test accuracy per round of all four methods; centralized training (50 epochs per round on the pooled client data) stays near 0.89, Ours rises above it from about round 13. Right: best-validation model test accuracy of FedAvg / DataGen / Ours / Centralized, overall 0.878 / 0.874 / 0.920 / 0.901 and on customers no client holds 0.708 / 0.708 / 0.822 / 0.768.">
</p>

**Ours stays ahead to the last round.** A client gets feedback in 70 % of its rounds (85–91 % from round 11 on;
the first feedback is for round 5–7, client2 of seed 1 not before round 11). Test accuracy of Ours stays at 0.909 on
average over rounds 13–30 (FedAvg 0.873), the best-validation rounds are 17, 21 and 29, and the last round's global
model is close to the picked one: 0.912 against FedAvg's 0.872 (better on 3/3 seeds, p = 0.008;
`python scripts/summarize.py --pick final`).

**Label mix of the feedback.** Taking simply the m most confident mistakes, whatever their label, makes the global model
oscillate. When it predicts too few churners, the mistakes are mostly churners (≈ 75 % of the feedback); every
client then generates N rows, as many as its real data and mostly churners, and the next global model predicts too
many churners (false positives jump from ≈ 20 to ≈ 500 in seed 1). Its mistakes are then mostly stayers (≈ 18 % churn),
and it swings back, every round. Fixing the label mix of the top-m removes the swing. Label mixes tried during development (same settings otherwise, 3 seeds,
the earlier run; only the half-per-label mix is kept in the code):

| label mix of the top-m | best-validation test | customers no client holds | last round | rounds 13–30: mean / std |
| --- | ---: | ---: | ---: | ---: |
| m most confident mistakes, any label | 0.904 | 0.789 | 0.859 | 0.873 / 0.021 |
| validation label ratio (16 % churn) | 0.917 | 0.812 | 0.901 | 0.905 / 0.009 |
| validation label ratio, `--gen-ratio 0.5` | 0.909 | 0.799 | 0.896 | 0.898 / 0.007 |
| **half per label (the code)** | **0.925** | **0.833** | **0.914** | **0.916 / 0.006** |
| FedAvg (for reference) | 0.878 | 0.705 | 0.875 | 0.873 / 0.004 |

Half per label is best on every column. Algorithm 1 is unchanged otherwise: the samples are still
each client's most confident mistakes, with W_d's top-k SHAP features.

For comparison, deciding feedback on the **global** model instead (every client gets feedback when the global model
stops improving, with the earlier any-label mix) gave 0.915 (0.922 / 0.912 / 0.911) and 0.897 at the last round.

**Choosing the generated-rows ratio.** Ours was run with `--gen-ratio` 0.1–2.0 (3 seeds each, m = N throughout, with
the global-model rule and the any-label mix above) and the ratio picked on **validation** accuracy of the best-validation global model:

| `--gen-ratio` | 0.1 | 0.25 | 0.5 | 0.75 | **1.0** | 1.5 | 2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 0.917 | 0.917 | 0.926 | 0.928 | **0.937** | 0.939 | 0.941 |
| std over seeds | 0.008 | 0.005 | 0.003 | 0.006 | 0.006 | 0.009 | 0.013 |
| test (reported, not used to pick) | 0.903 | 0.905 | 0.906 | 0.912 | **0.915** | 0.913 | 0.920 |

Validation keeps rising up to 2.0, but past 1.0 by less than the spread between seeds. 1.0 is the smallest ratio
within one standard deviation of the best (0.941 − 0.013), so it is the default: the generated rows match the local
data in size instead of outnumbering it. Validation also favours large ratios somewhat, because the feedback is drawn
from the validation half itself (the validation − test gap grows from 0.014 at 0.1 to 0.022 at 1.0–2.0); a fully
unbiased choice would need a third split of the server data.

**30 rounds are enough.** Runs of 100 rounds (3 seeds, an earlier setting: global-model rule, m = 200, ratio 0.5)
reach the same best-validation model as 30 rounds (Ours 0.907 vs 0.908 at round 100, FedAvg 0.878 both): accuracy
stays flat once feedback is sent every round.

---

## Logs and output

Everything a run produces lives under its `--log-dir`:

| Path | Content |
| --- | --- |
| `summary_log.csv` | one row per round (round 0 = initial weights): validation and test accuracy, precision, recall, F1, AUC, confusion matrix, F1-tuned threshold metrics, per-group test accuracy (`test_grp_*`), each client's local model on the test half (`local_<client>_test_*`) and on the validation half (`local_<client>_val_accuracy`), the per-client feedback decision (`fb_next_<client>`, `feedback_clients`, `feedback_next_round`), the global model's plateau (`plateau`, logged only) |
| `summary_time.csv` | per-round wall clock: round, aggregation and feedback time |
| `server_config.json` | the server `CONFIG` of that run |
| `feedback_logs/feedback_round_<N>_client_<id>.json` | the masked feedback sent to that client (features, label, and which model was W_d) |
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
