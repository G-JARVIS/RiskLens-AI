from fastapi.testclient import TestClient
from risklens.api import app

client = TestClient(app)
SAMPLE = dict(years_in_business=8, employee_count=250, annual_revenue_musd=40.0, has_soc2=1,
              has_iso27001=0, has_dpa=1, past_incidents_3y=1, days_since_last_audit=200,
              late_delivery_pct=5.0, subcontractor_count=3, data_access_level="limited",
              country_risk="low", industry="saas")

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_predict():
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    assert r.json()["risk_level"] in {"low", "medium", "high"}

def test_validation_rejects_bad_input():
    bad = {**SAMPLE, "country_risk": "unknown"}
    assert client.post("/predict", json=bad).status_code == 422
