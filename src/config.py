"""Every judgment call in the project lives here. Be ready to defend each one."""
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
API = "https://api.fdic.gov/banks"

FIRST_QUARTER = "2001-03-31"
# A quarterly report is not public on the last day of the quarter.
REPORTING_LAG_DAYS = 45
# How far ahead the model warns.
HORIZON_DAYS = 365

# Splits are by prediction date. A row is used only if its whole outcome
# window closes before the next period starts, so no outcome leaks forward.
TRAIN_END = "2011-01-01"
VALID_END = "2015-01-01"

# Supervisors can only review so many banks: how many do we flag per quarter?
WATCHLIST_SIZE = 50
# An early catch is a flag at least this many days before failure.
EARLY_DAYS = 180
# Leverage ratio at which a bank's capital still looks fine.
WELL_CAPITALIZED = 0.05

FIELDS = [
    "CERT", "NAME", "STALP", "REPDTE", "ASSET", "DEP", "DEPUNINS", "EQ", "ROA", "NIMY",
    "EEFFR", "NCLNLS", "P3ASSET", "LNLSGR", "LNATRES", "LNRECONS", "LNRENRES",
    "SC", "SCHA", "SCHF", "BRO", "CHBAL", "RBC1AAJ",
]
