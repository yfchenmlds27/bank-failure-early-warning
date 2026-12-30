import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import FIELDS
from panel import FEATURES, build
from train import run, split


def report(cert, date, **kw):
    return {**dict.fromkeys(FIELDS, 1.0), "CERT": cert, "NAME": "B", "STALP": "IL",
            "REPDTE": date, "ASSET": 100.0, "EQ": 10.0, **kw}


def fails(*rows):
    return pd.DataFrame(rows, columns=["CERT", "FAILDATE", "RESTYPE"])


def test_label_window():
    fin = pd.DataFrame([report(c, "20081231") for c in (1, 2, 3, 4)])
    f = fails((1, "6/30/2009", "FAILURE"), (2, "1/15/2009", "FAILURE"), (3, "6/30/2011", "FAILURE"),
              (4, "6/30/2009", "ASSISTANCE"))
    y = build(fin, f, "2026-01-01").set_index("CERT")["y"]
    assert y.to_dict() == {1: 1, 3: 0, 4: 0}  # bank 2 failed before its report was public


def test_unfinished_window_is_unknown():
    p = build(pd.DataFrame([report(1, "20251231")]), fails((9, "1/1/2009", "FAILURE")), "2026-06-01")
    assert not p["known"].any()


def test_features_never_use_later_reports():
    dates = pd.date_range("2005-03-31", periods=12, freq="QE").strftime("%Y%m%d")
    fin = pd.DataFrame([report(1, d, ASSET=100.0 + i, EQ=10 + i / 3) for i, d in enumerate(dates)])
    f = fails((9, "1/1/2009", "FAILURE"))
    a, b = build(fin, f, "2026-01-01"), build(fin.iloc[:8], f, "2026-01-01")
    pd.testing.assert_frame_equal(a[FEATURES].iloc[:8].reset_index(drop=True), b[FEATURES].reset_index(drop=True))
    assert np.isclose(a["asset_growth_1y"].iloc[4], 104 / 100 - 1)


def test_growth_blank_when_a_quarter_is_missing():
    fin = pd.DataFrame([report(1, d) for d in ("20050331", "20050630", "20050930", "20051231", "20060630")])
    assert build(fin, fails((9, "1/1/2009", "FAILURE")), "2026-01-01")["asset_growth_1y"].isna().all()


def test_split_and_pipeline_on_simulated_banks():
    rng, rows, f = np.random.default_rng(0), [], []
    for q in pd.date_range("2005-03-31", "2019-12-31", freq="QE"):
        for c in range(1, 301):
            weak = c % 10 == 0
            rows.append(report(c, q.strftime("%Y%m%d"), EQ=rng.normal(3 if weak else 10, .5)))
    f = [(c, f"6/30/{y}", "FAILURE") for c, y in zip(range(10, 301, 10), [2009, 2010, 2013, 2014, 2018, 2019] * 5)]
    fin, f = pd.DataFrame(rows), fails(*f)
    fin = fin.merge(f, on="CERT", how="left")
    fin = fin[~(pd.to_datetime(fin["REPDTE"]) > pd.to_datetime(fin["FAILDATE"]))]
    panel = build(fin, f, "2026-01-01")
    s = split(panel)
    assert s["train"]["window_end"].max() < s["valid"]["pred_date"].min()
    assert s["valid"]["window_end"].max() < s["test"]["pred_date"].min()
    for final in (False, True):
        _, t, _ = run(panel, final)
        assert (t["roc_auc"].astype(float) > 0.8).all()
