import joblib
import numpy as np
import pandas as pd
import shap

REVIEW_THRESHOLD = 0.60  # below this confidence, route to a human reviewer

class RiskModel:
    def __init__(self, path="models/risklens.joblib"):
        art = joblib.load(path)
        self.pre, self.model, self.labels = art["pre"], art["model"], art["labels"]
        self.cols = art["raw_columns"]
        self.names = self.pre.get_feature_names_out()
        self.explainer = shap.TreeExplainer(self.model)

    def predict(self, record: dict, top_k: int = 5) -> dict:
        X = self.pre.transform(pd.DataFrame([record])[self.cols])
        proba = self.model.predict_proba(X)[0]
        cls = int(proba.argmax())
        sv = self.explainer.shap_values(X)
        vals = sv[cls][0] if isinstance(sv, list) else np.asarray(sv)[0, :, cls]
        top = np.argsort(-np.abs(vals))[:top_k]
        confidence = float(proba[cls])
        return {
            "risk_level": self.labels[cls],
            "confidence": round(confidence, 4),
            "probabilities": {l: round(float(p), 4) for l, p in zip(self.labels, proba)},
            "top_factors": [{"feature": str(self.names[i]), "shap_value": round(float(vals[i]), 4)} for i in top],
            "needs_human_review": confidence < REVIEW_THRESHOLD,
        }