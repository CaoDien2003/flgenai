"""Non-IID split of the customer churn table (dataset/churners_raw/BankChurners.csv) with a server domain clients lack.

- Server = a stratified random sample of ALL customers (natural churn rate, every transaction level).
- Clients = only customers with Total_Trans_Ct >= --trans-threshold. Low-transaction customers hold ~71 % of all
  churners at threshold 50, so no client ever sees the group that churns most. Each client also gets its own churn
  rate and size (label + quantity skew). Low-transaction rows outside the server are left unused.
- Label column renamed to "Exited" (1 = Attrited Customer), the target column of server_tabular.py / client_tabular.py.
- Dropped: CLIENTNUM (an id) and the two Naive_Bayes_* columns (model outputs that leak the label).
- Skewed money / ratio columns are log1p-transformed; numeric columns are standardized with the clients' pooled stats.

Layouts: v1 (40 % server, clients differ in churn rate and size) and v2 (~60 % server; small clients that each also
miss their own kind of customer: only very active / only young / only high income / only women / very little data).

Writes dataset/server/{test_server.csv, test_server_groups.csv} and dataset/client/{train1..5.csv, train_total.csv}.
The shipped files are layout v2, seed 0 (the defaults).

    python scripts/make_split.py
"""

import argparse
import os

import numpy as np
import pandas as pd

T = "Exited"
LOG = ["Credit_Limit", "Avg_Open_To_Buy", "Total_Trans_Amt", "Total_Amt_Chng_Q4_Q1", "Total_Ct_Chng_Q4_Q1"]
CATEGORICAL = ["Gender", "Education_Level", "Marital_Status", "Income_Category", "Card_Category"]
HIGH_INCOME = ["$60K - $80K", "$80K - $120K", "$120K +"]
ANY = lambda d: d.index == d.index
# (name, churn rate, rows, extra filter on the raw columns) -- every client only holds high-transaction customers
LAYOUTS = {
    # v1: 40 % server; clients differ only in churn rate and size
    "v1": dict(server_rows=4000, clients=[
        ("client1", 0.03, 1500, ANY),
        ("client2", 0.15, 500, ANY),
        ("client3", 0.05, 1000, ANY),
        ("client4", 0.20, 300, ANY),
        ("client5", 0.06, 700, ANY),
    ]),
    # v2: ~60 % server; small clients, each also missing its own kind of customer
    "v2": dict(server_rows=6000, clients=[
        ("client1", 0.02, 900, lambda d: d.Total_Trans_Ct >= 60),               # only very active customers
        ("client2", 0.06, 500, lambda d: d.Customer_Age < 45),                  # only young customers
        ("client3", 0.10, 400, lambda d: d.Income_Category.isin(HIGH_INCOME)),  # only high income
        ("client4", 0.04, 500, lambda d: d.Gender == "F"),                      # only women
        ("client5", 0.15, 200, ANY),                                            # very little data
    ]),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", default="dataset/churners_raw/BankChurners.csv")
    parser.add_argument("--out", default="dataset")
    parser.add_argument("--layout", choices=list(LAYOUTS), default="v2")
    parser.add_argument("--trans-threshold", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    layout = LAYOUTS[args.layout]

    raw = pd.read_csv(args.raw)
    raw = raw.drop(columns=["CLIENTNUM"] + [c for c in raw if c.startswith("Naive_Bayes")])
    raw[T] = (raw.pop("Attrition_Flag") == "Attrited Customer").astype(int)
    for c in LOG:
        raw[c] = np.log1p(raw[c])
    enc = pd.get_dummies(raw, columns=CATEGORICAL, dtype=float)
    numeric = [c for c in raw.columns if c not in CATEGORICAL + [T]]

    server = enc.groupby(T, group_keys=False).apply(
        lambda g: g.sample(int(round(layout["server_rows"] * len(g) / len(enc))), random_state=int(rng.integers(1e9))))
    pool = enc.drop(index=server.index)
    pool = pool[raw.loc[pool.index, "Total_Trans_Ct"] >= args.trans_threshold]

    used, shards = set(), []
    for name, churn, n, keep in layout["clients"]:
        cand = pool[~pool.index.isin(used) & np.asarray(keep(raw.loc[pool.index]))]
        n_pos = int(round(churn * n))
        pos = cand[cand[T] == 1]
        if len(pos) < n_pos or (cand[T] == 0).sum() < n - n_pos:
            raise SystemExit(f"{name}: needs {n_pos} churners / {n - n_pos} stayers, has {len(pos)} / {(cand[T] == 0).sum()}")
        pos = pos.sample(n_pos, random_state=int(rng.integers(1e9)))
        neg = cand[cand[T] == 0].sample(n - n_pos, random_state=int(rng.integers(1e9)))
        shard = pd.concat([pos, neg]).sample(frac=1.0, random_state=int(rng.integers(1e9)))
        used.update(shard.index)
        shards.append((name, shard))

    clients_all = pd.concat([s for _, s in shards])
    cols = [c for c in enc.columns if c != T] + [T]
    mean, std = clients_all[numeric].mean(), clients_all[numeric].std()

    def scale(df):
        df = df[cols].copy()
        df[numeric] = (df[numeric] - mean) / std
        return df.reset_index(drop=True)

    srv_dir, cli_dir = os.path.join(args.out, "server"), os.path.join(args.out, "client")
    os.makedirs(srv_dir, exist_ok=True)
    os.makedirs(cli_dir, exist_ok=True)
    def describe(owner, idx):
        r = raw.loc[idx]
        return {"owner": owner, "rows": len(r), "% of data": len(r) / len(raw), "churn": r[T].mean(),
                "churners": int(r[T].sum()), f"Trans_Ct<{args.trans_threshold}": (r.Total_Trans_Ct < args.trans_threshold).mean(),
                "age<45": (r.Customer_Age < 45).mean(), "income>=60K": r.Income_Category.isin(HIGH_INCOME).mean(),
                "female": (r.Gender == "F").mean()}
    rows = [describe("server", server.index)]
    scale(server).to_csv(os.path.join(srv_dir, "test_server.csv"), index=False)
    # row-aligned with test_server.csv, for server_tabular.py --group-csv: "missing" = a kind no client holds
    pd.DataFrame({"group": np.where(raw.loc[server.index, "Total_Trans_Ct"] < args.trans_threshold, "missing", "seen")}
                 ).to_csv(os.path.join(srv_dir, "test_server_groups.csv"), index=False)
    total = []
    for i, (name, shard) in enumerate(shards, 1):
        s = scale(shard)
        s.to_csv(os.path.join(cli_dir, f"train{i}.csv"), index=False)
        total.append(s)
        rows.append(describe(name, shard.index))
    pd.concat(total).sample(frac=1.0, random_state=args.seed).to_csv(os.path.join(cli_dir, "train_total.csv"), index=False)

    print(f"{len(cols) - 1} features")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("server rows that also appear in a client:", len(set(server.index) & used))


if __name__ == "__main__":
    main()
