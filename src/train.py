"""Compare a one-ratio rule, logistic regression and gradient boosting, split by time."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA, EARLY_DAYS, TRAIN_END, VALID_END, WATCHLIST_SIZE, WELL_CAPITALIZED
from panel import FEATURES


def split(panel):
    p, t, v = panel[panel["known"]], pd.Timestamp(TRAIN_END), pd.Timestamp(VALID_END)
    return {
        "train": p[p["window_end"] < t],
        "valid": p[(p["pred_date"] >= t) & (p["window_end"] < v)],
        "test": p[p["pred_date"] >= v],
    }


class Clip(TransformerMixin, BaseEstimator):
    """Limit extreme values but keep detail in the tails, where failing banks sit."""

    def fit(self, X, y=None):
        self.low_, self.high_ = X.quantile(0.0005), X.quantile(0.9995)
        return self

    def transform(self, X):
        return X.clip(self.low_, self.high_, axis=1)


class SampledBoosting(ClassifierMixin, BaseEstimator):
    """Boosting on all failures plus a sample of healthy banks, averaged over seeds.

    Boosting groups each feature into about 255 bins. On the full data nearly every
    failing bank shares the lowest equity bin, so the model cannot rank them.
    Sampling healthy banks spreads the failing ones out. Probabilities are then
    corrected back to the true failure rate.
    """

    def __init__(self, ratio=20, seeds=5):
        self.ratio, self.seeds = ratio, seeds

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        n = min(len(neg), self.ratio * len(pos))
        self.kept_, self.models_ = n / len(neg), []
        for seed in range(self.seeds):
            i = np.r_[pos, np.random.default_rng(seed).choice(neg, n, replace=False)]
            self.models_.append(HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=20,
                l2_regularization=1.0, early_stopping=False, random_state=seed).fit(X.iloc[i], y.iloc[i]))
        return self

    def predict_proba(self, X):
        q = np.array([m.predict_proba(X)[:, 1] for m in self.models_])
        p = (self.kept_ * q / (self.kept_ * q + 1 - q)).mean(axis=0)
        return np.c_[1 - p, p]


def models():
    return {
        "logistic": make_pipeline(
            Clip(), SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(), LogisticRegression(max_iter=3000)),
        "boosting": SampledBoosting(),
    }


def watchlist(d):
    """Flag the highest-risk banks within each quarter, as a supervisor would."""
    return d.groupby("REPDTE")["s"].rank(ascending=False, method="first") <= WATCHLIST_SIZE


def caught(d):
    """For each failed bank: was it on the watchlist at least once?"""
    return d[d["y"].eq(1)].groupby("CERT")["flag"].any()


def evaluate(df, score, is_prob=True):
    d = df.assign(s=score)
    if not 0 < d["y"].sum() < len(d):
        return {"failed_banks": d.loc[d["y"].eq(1), "CERT"].nunique()}
    d["flag"] = watchlist(d)
    every = caught(d)
    early = caught(d[~((d["FAILDATE"] - d["pred_date"]).dt.days < EARLY_DAYS)])
    # A separate watchlist drawn only from banks whose capital still looks fine.
    w = d[d["leverage_ratio"] >= WELL_CAPITALIZED].copy()
    w["flag"] = watchlist(w)
    healthy = caught(w)
    show = lambda c: f"{int(c.sum())}/{len(c)}"
    return {
        "caught": show(every), "caught_early": show(early), "caught_well_capitalized": show(healthy),
        "flags_per_true": round(d["flag"].sum() / max(1, (d["flag"] & d["y"].eq(1)).sum()), 1),
        "pr_auc": round(average_precision_score(d["y"], d["s"]), 3), "base_rate": round(d["y"].mean(), 5),
        "roc_auc": round(roc_auc_score(d["y"], d["s"]), 3),
        "brier": round(brier_score_loss(d["y"], d["s"]), 5) if is_prob else None,
    }


def run(panel, final=False):
    """Choose on validation. Open the test set once, with --final."""
    s = split(panel)
    part = "test" if final else "valid"
    fit = pd.concat([s["train"], s["valid"]]) if final else s["train"]
    out, scored = {}, s[part][["CERT", "NAME", "REPDTE", "pred_date", "FAILDATE", "leverage_ratio", "y"]].copy()
    rule = -s[part]["equity_ratio"].fillna(s["train"]["equity_ratio"].median())
    out["rule: lowest equity"] = evaluate(s[part], rule, is_prob=False)
    for name, m in models().items():
        m.fit(fit[FEATURES], fit["y"])
        scored[name] = m.predict_proba(s[part][FEATURES])[:, 1]
        out[name] = evaluate(s[part], scored[name])
    return part, pd.DataFrame(out).T, scored


if __name__ == "__main__":
    import sys
    part, table, scored = run(pd.read_parquet(DATA / "panel.parquet"), "--final" in sys.argv)
    print(f"Results on {part}\n{table.to_string()}")
    scored.to_parquet(DATA / f"scores_{part}.parquet")
