"""Download quarterly bank financials and the failure list from the FDIC API."""
import time

import pandas as pd
import requests

from config import API, DATA, FIELDS, FIRST_QUARTER

PAGE = 10_000


def get_all(endpoint, **params):
    """Read every page and check the row count against the API's own total."""
    rows, total = [], None
    while total is None or len(rows) < total:
        for attempt in range(5):
            try:
                r = requests.get(f"{API}/{endpoint}", timeout=120,
                                 params={**params, "limit": PAGE, "offset": len(rows)})
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        body = r.json()
        total = body["meta"]["total"]
        page = [d["data"] for d in body["data"]]
        if not page and len(rows) < total:
            raise RuntimeError(f"{endpoint}: got {len(rows)} of {total} rows")
        rows += page
    return pd.DataFrame(rows)


def main():
    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.today().normalize()

    failures = get_all("failures", fields="NAME,CERT,FAILDATE,RESTYPE,QBFASSET", sort_by="FAILDATE")
    failures["PULLED"] = today
    failures.to_parquet(raw / "failures.parquet")
    print(f"failures: {len(failures):,}")

    for q in pd.date_range(FIRST_QUARTER, today, freq="QE"):
        path = raw / f"fin_{q:%Y%m%d}.parquet"
        if path.exists():
            continue
        df = get_all("financials", filters=f"REPDTE:{q:%Y%m%d}", fields=",".join(FIELDS), sort_by="CERT")
        if df.empty:
            print(f"{q:%Y-%m-%d}: not published yet")
            continue
        missing = [f for f in FIELDS if f not in df]
        df.to_parquet(path)
        print(f"{q:%Y-%m-%d}: {len(df):,} banks" + (f"  missing {missing}" if missing else ""))


if __name__ == "__main__":
    main()
