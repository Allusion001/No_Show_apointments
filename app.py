import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="No-Show Risk Predictor", page_icon="🏥")
bundle = joblib.load("model.joblib")
model, features = bundle["model"], bundle["features"]

st.title("🏥 Appointment No-Show Risk Predictor")
st.caption("Portfolio demo trained on 110K Brazilian outpatient appointments (2016). Not for clinical use.")

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 0, 100, 35)
    gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
    booked = st.date_input("Date booked")
    appt = st.date_input("Appointment date")
    sched_hour = st.slider("Hour booked", 0, 23, 10)
    sms = st.checkbox("SMS reminder sent")
with col2:
    prev_appts = st.number_input("Previous appointments", 0, 50, 0)
    prev_noshows = st.number_input("Previous no-shows", 0, 50, 0)
    scholarship = st.checkbox("Welfare scholarship")
    hypertension = st.checkbox("Hypertension")
    diabetes = st.checkbox("Diabetes")
    alcoholism = st.checkbox("Alcoholism")
    handicap = st.checkbox("Handicap")

wait_days = (appt - booked).days
if wait_days < 0:
    st.error("Appointment date must be on or after the booking date.")
    st.stop()
if prev_noshows > prev_appts:
    st.error("Previous no-shows can't exceed previous appointments.")
    st.stop()

row = pd.DataFrame([{
    "Age": age, "Gender": int(gender == "Female"),
    "Scholarship": int(scholarship), "Hypertension": int(hypertension),
    "Diabetes": int(diabetes), "Alcoholism": int(alcoholism),
    "Handicap": int(handicap), "SMS_received": int(sms),
    "WaitDays": wait_days, "ApptDOW": appt.weekday(), "SchedHour": sched_hour,
    "PrevAppts": prev_appts,
    "PrevNoShowRate": prev_noshows / prev_appts if prev_appts else 0.0,
}])[features]

if st.button("Predict risk", type="primary"):
    p = model.predict_proba(row)[0, 1]
    if p >= bundle["high_risk_threshold"]:
        st.error("🔴 High risk: top 20% of appointments. Suggest a reminder call.")
    elif p >= bundle["low_risk_threshold"]:
        st.warning("🟡 Medium risk")
    else:
        st.success("🟢 Low risk")
    st.caption("Risk tiers are relative to the test set. The raw score is not a literal probability because the model was trained with class weighting.")
