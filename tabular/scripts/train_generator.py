"""Retrain the TVAE generator that clients sample synthetic rows from.

Low-cardinality columns are declared categorical, so binary (one-hot / flag) columns keep their real values.
The shipped models/tvae_gen.pkl is TVAE, 300 epochs, fitted on the clients' pooled data only
(dataset/client/train_total.csv): no server row is ever seen by the generator. Every client of every run uses it.

    python scripts/train_generator.py            # -> models/tvae_gen.pkl
"""

import argparse
import pickle
import warnings

import pandas as pd
from sdv.metadata import SingleTableMetadata
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer

warnings.filterwarnings("ignore")


def build_metadata(df: pd.DataFrame, max_categories: int) -> SingleTableMetadata:
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(df)
    for col in df.columns:
        sdtype = "categorical" if df[col].nunique() <= max_categories else "numerical"
        metadata.update_column(col, sdtype=sdtype)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-csv", default="dataset/client/train_total.csv")
    parser.add_argument("--out", default="models/tvae_gen.pkl")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--model", choices=["tvae", "ctgan"], default="tvae")
    parser.add_argument("--max-rows", type=int, default=None, help="Fit on a random subset of this many rows")
    parser.add_argument("--max-categories", type=int, default=11,
                        help="Columns with at most this many distinct values are categorical")
    args = parser.parse_args()

    df = pd.read_csv(args.train_csv)
    if args.max_rows and len(df) > args.max_rows:
        df = df.sample(args.max_rows, random_state=0)
    metadata = build_metadata(df, args.max_categories)
    categorical = [c for c, m in metadata.columns.items() if m["sdtype"] == "categorical"]
    print(f"[GEN] {len(df)} rows | categorical columns: {categorical}")

    synthesizer = (CTGANSynthesizer if args.model == "ctgan" else TVAESynthesizer)(metadata, epochs=args.epochs)
    synthesizer.fit(df)

    with open(args.out, "wb") as f:
        pickle.dump(synthesizer, f)
    print(f"[GEN] Saved generator to {args.out}")


if __name__ == "__main__":
    main()
