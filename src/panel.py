"""Turn raw reports into one row per bank per quarter, using only what was public then."""
import numpy as np
import pandas as pd

from config import DATA, FIELDS, HORIZON_DAYS, REPORTING_LAG_DAYS

FEATURES = [
    "equity_ratio", "leverage_ratio", "roa", "net_interest_margin", "efficiency",
    "noncurrent_loans", "past_due_assets", "loan_loss_reserve", "construction_loans",
    "commercial_real_estate", "cash_ratio", "securities_ratio", "uninsured_deposits",
    "brokered_deposits", "htm_loss_to_equity", "log_assets", "asset_growth_1y", "equity_change_1y",
]


def label(df, failures, pulled):
    """1 if the bank fails within the horizon after its report became public."""
    f = failures[failures["RESTYPE"].eq("FAILURE")].copy()
    f["FAILDATE"] = pd.to_datetime(f["FAILDATE"])
    f = f.dropna(subset=["CERT"]).astype({"CERT": "int64"})
    # A CERT can appear more than once in history: match the next failure after each report.
    f = f[["CERT", "FAILDATE"]].sort_values("FAILDATE")
    out = pd.merge_asof(df.sort_values("REPDTE"), f, left_on="REPDTE", right_on="FAILDATE",
                        by="CERT", direction="forward")
    out["pred_date"] = out["REPDTE"] + pd.Timedelta(days=REPORTING_LAG_DAYS)
    out["window_end"] = out["pred_date"] + pd.Timedelta(days=HORIZON_DAYS)
    out["y"] = (out["FAILDATE"] <= out["window_end"]).astype(int)
    # Already failed before anyone could have read the report.
    out = out[~(out["FAILDATE"] <= out["pred_date"])].copy()
    # Outcome not known yet: keep for live scoring, never for training or testing.
    out["known"] = out["window_end"] <= pulled
    return out


def features(df):
    df = df.sort_values(["CERT", "REPDTE"]).copy()
    div = lambda a, b: df[a] / df[b].where(df[b] > 0)
    df["equity_ratio"] = div("EQ", "ASSET")
    df["leverage_ratio"] = df["RBC1AAJ"] / 100
    df["roa"], df["net_interest_margin"] = df["ROA"] / 100, df["NIMY"] / 100
    df["efficiency"] = df["EEFFR"] / 100
    df["noncurrent_loans"] = div("NCLNLS", "LNLSGR")
    df["past_due_assets"] = div("P3ASSET", "ASSET")
    df["loan_loss_reserve"] = div("LNATRES", "LNLSGR")
    df["construction_loans"] = div("LNRECONS", "ASSET")
    df["commercial_real_estate"] = div("LNRENRES", "ASSET")
    df["cash_ratio"] = div("CHBAL", "ASSET")
    df["securities_ratio"] = div("SC", "ASSET")
    df["uninsured_deposits"] = div("DEPUNINS", "DEP")
    df["brokered_deposits"] = div("BRO", "DEP")
    # Loss on held-to-maturity bonds that book equity does not show.
    df["htm_loss_to_equity"] = (df["SCHA"] - df["SCHF"]) / df["EQ"].where(df["EQ"] > 0)
    df["log_assets"] = np.log(df["ASSET"].where(df["ASSET"] > 0))
    # One-year changes, only when the earlier report is exactly four quarters back.
    g = df.groupby("CERT")
    ok = g["REPDTE"].shift(4).eq(df["REPDTE"] - pd.DateOffset(years=1) + pd.offsets.MonthEnd(0))
    df["asset_growth_1y"] = (df["ASSET"] / g["ASSET"].shift(4) - 1).where(ok)
    df["equity_change_1y"] = (df["equity_ratio"] - g["equity_ratio"].shift(4)).where(ok)
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    return df


def build(fin, failures, pulled):
    fin = fin.reindex(columns=FIELDS).copy()
    fin["REPDTE"] = pd.to_datetime(fin["REPDTE"].astype(str))
    fin["CERT"] = fin["CERT"].astype("int64")
    num = [c for c in FIELDS if c not in ("CERT", "NAME", "STALP", "REPDTE")]
    fin[num] = fin[num].apply(pd.to_numeric, errors="coerce")
    if fin.duplicated(["CERT", "REPDTE"]).any():
        raise ValueError("duplicate bank-quarter rows")
    return label(features(fin), failures, pd.Timestamp(pulled))


def main():
    raw = DATA / "raw"
    failures = pd.read_parquet(raw / "failures.parquet")
    fin = pd.concat([pd.read_parquet(p) for p in sorted(raw.glob("fin_*.parquet"))])
    panel = build(fin, failures, failures["PULLED"].iloc[0])
    panel.to_parquet(DATA / "panel.parquet")
    known = panel[panel["known"]]
    print(f"{len(panel):,} bank-quarters, {panel['CERT'].nunique():,} banks")
    print(f"{known['y'].sum():,} positive rows from {known.loc[known['y'].eq(1), 'CERT'].nunique()} failed banks")
    print("\nPositive rows by year\n", known.groupby(known["pred_date"].dt.year)["y"].agg(["size", "sum"]))
    print("\nShare missing\n", panel[FEATURES].isna().mean().round(3).sort_values(ascending=False))


if __name__ == "__main__":
    main()
