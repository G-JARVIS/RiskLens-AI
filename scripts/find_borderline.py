import pandas as pd
from risklens.explain import RiskModel

m = RiskModel()
df = pd.read_csv("data/vendors.csv").drop(columns=["risk_level"])
found = 0
for _, row in df.head(1000).iterrows():
    r = m.predict(row.to_dict())
    if r["needs_human_review"]:
        print(f"confidence {r['confidence']:.0%}, predicted {r['risk_level']}")
        print(row.to_dict(), "\n")
        found += 1
        if found == 3:
            break
