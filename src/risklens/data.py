import numpy as np
import pandas as pd

ACCESS = {"none": 0.0, "limited": 1.0, "full": 2.5}
COUNTRY = {"low": 0.0, "medium": 0.8, "high": 2.0}

def generate(n: int = 4000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "years_in_business": rng.integers(1, 40, n),
        "employee_count": rng.integers(5, 20000, n),
        "annual_revenue_musd": rng.lognormal(3, 1.2, n).round(2),
        "has_soc2": rng.integers(0, 2, n),
        "has_iso27001": rng.integers(0, 2, n),
        "has_dpa": rng.integers(0, 2, n),
        "past_incidents_3y": rng.poisson(1.0, n),
        "days_since_last_audit": rng.integers(0, 1000, n),
        "late_delivery_pct": (rng.beta(2, 12, n) * 100).round(2),
        "subcontractor_count": rng.poisson(4, n),
        "data_access_level": rng.choice(list(ACCESS), n, p=[.3, .45, .25]),
        "country_risk": rng.choice(list(COUNTRY), n, p=[.6, .28, .12]),
        "industry": rng.choice(["saas", "logistics", "finance", "healthcare", "manufacturing"], n),
    })
    score = (
        1.2 * df.past_incidents_3y + 0.004 * df.days_since_last_audit
        + 0.05 * df.late_delivery_pct + 0.15 * df.subcontractor_count
        + df.data_access_level.map(ACCESS) + df.country_risk.map(COUNTRY)
        - 1.0 * df.has_soc2 - 0.8 * df.has_iso27001 - 0.7 * df.has_dpa
        - 0.03 * df.years_in_business + rng.normal(0, 1.0, n)
    )
    q50, q80 = score.quantile([0.5, 0.8])
    df["risk_level"] = np.where(score <= q50, "low", np.where(score <= q80, "medium", "high"))
    return df

if __name__ == "__main__":
    generate().to_csv("data/vendors.csv", index=False)
    print("Saved data/vendors.csv")