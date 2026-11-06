import requests
import streamlit as st

st.title("RiskLens AI – Vendor Risk Assessment")
API = st.sidebar.text_input("API URL", "http://127.0.0.1:8000")

c1, c2 = st.columns(2)
with c1:
    years = st.number_input("Years in business", 0, 100, 8)
    emp = st.number_input("Employees", 1, 100000, 250)
    rev = st.number_input("Revenue (M USD)", 0.0, 100000.0, 40.0)
    inc = st.number_input("Incidents (3y)", 0, 50, 2)
    audit = st.number_input("Days since last audit", 0, 3000, 400)
    late = st.slider("Late deliveries %", 0.0, 100.0, 12.0)
    subs = st.number_input("Subcontractors", 0, 100, 5)
with c2:
    soc2 = st.checkbox("SOC 2")
    iso = st.checkbox("ISO 27001")
    dpa = st.checkbox("Signed DPA")
    access = st.selectbox("Data access", ["none", "limited", "full"], index=1)
    country = st.selectbox("Country risk", ["low", "medium", "high"])
    industry = st.selectbox("Industry", ["saas", "logistics", "finance", "healthcare", "manufacturing"])

if st.button("Assess vendor"):
    payload = dict(years_in_business=years, employee_count=emp, annual_revenue_musd=rev,
                   has_soc2=int(soc2), has_iso27001=int(iso), has_dpa=int(dpa),
                   past_incidents_3y=inc, days_since_last_audit=audit, late_delivery_pct=late,
                   subcontractor_count=subs, data_access_level=access,
                   country_risk=country, industry=industry)
    r = requests.post(f"{API}/predict", json=payload, timeout=30)
    res = r.json()
    st.metric("Risk level", res["risk_level"].upper(), f'confidence {res["confidence"]:.0%}')
    if res["needs_human_review"]:
        st.warning("Low confidence: route to a human reviewer.")
    st.bar_chart({f["feature"]: f["shap_value"] for f in res["top_factors"]})
    st.json(res["probabilities"])