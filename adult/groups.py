from pathlib import Path
import json
from adult.sampling import train

out = Path("adult")
groups = ["Husband", "Not-in-family"]


def profile(x):
    return dict(
        n=len(x),
        mean_weekly_hours=round(x["hours-per-week"].mean(), 2),
        short_pct=round(100 * (x["hours-per-week"] < 35).mean(), 2),
        high_income_pct=round(100 * x.income.eq(">50K").mean(), 2),
    )
