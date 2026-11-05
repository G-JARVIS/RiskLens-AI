from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field
from risklens.explain import RiskModel

app = FastAPI(title="RiskLens AI", version="0.1.0")
_model = None

def get_model():
    global _model
    if _model is None:
        _model = RiskModel()
    return _model

class Vendor(BaseModel):
    years_in_business: int = Field(ge=0, le=200)
    employee_count: int = Field(ge=1)
    annual_revenue_musd: float = Field(ge=0)
    has_soc2: Literal[0, 1]
    has_iso27001: Literal[0, 1]
    has_dpa: Literal[0, 1]
    past_incidents_3y: int = Field(ge=0)
    days_since_last_audit: int = Field(ge=0)
    late_delivery_pct: float = Field(ge=0, le=100)
    subcontractor_count: int = Field(ge=0)
    data_access_level: Literal["none", "limited", "full"]
    country_risk: Literal["low", "medium", "high"]
    industry: Literal["saas", "logistics", "finance", "healthcare", "manufacturing"]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(v: Vendor):
    return get_model().predict(v.model_dump())