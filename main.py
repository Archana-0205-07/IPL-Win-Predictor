import streamlit as st
import pandas as pd
import numpy as np
import pickle

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="IPL Win Predictor", layout="wide")

# =========================
# LOAD MODEL
# =========================
model = pickle.load(open("models/ipl_predictor.pkl", "rb"))
model_columns = pickle.load(open("models/model_columns.pkl", "rb"))

# =========================
# TEAMS & CITIES
# =========================
teams = [
    'Sunrisers Hyderabad',
    'Mumbai Indians',
    'Royal Challengers Bangalore',
    'Kolkata Knight Riders',
    'Kings XI Punjab',
    'Chennai Super Kings',
    'Rajasthan Royals',
    'Delhi Capitals'
]

cities = ['Hyderabad', 'Bangalore', 'Mumbai', 'Kolkata', 'Delhi', 'Chennai', 'Jaipur']

# =========================
# HEADER
# =========================
st.title("🏏 IPL Win Predictor Dashboard")
st.markdown("### AI-powered match win probability system")

# =========================
# LAYOUT
# =========================
col1, col2, col3 = st.columns(3)

with col1:
    batting_team = st.selectbox("🏏 Batting Team", teams)
    target = st.number_input("🎯 Target Score", min_value=0.0)
    overs_left = st.number_input("⏳ Overs Left", min_value=0.1, max_value=20.0)

with col2:
    bowling_team = st.selectbox("🎳 Bowling Team", teams)
    score = st.number_input("📊 Current Score", min_value=0.0)
    wickets = st.number_input("🏃 Wickets Left", min_value=0.0, max_value=10.0)

with col3:
    city = st.selectbox("📍 City", cities)

# =========================
# VALIDATION
# =========================
error_box = st.empty()

if batting_team == bowling_team:
    error_box.error("❌ Batting and Bowling team cannot be same")

# =========================
# BUTTON
# =========================
predict = st.button("🚀 Predict Win Probability")

if predict:

    if batting_team == bowling_team:
        st.stop()

    runs_left = target - score
    balls_left = overs_left * 6

    current_run_rate = (score * 6) / (120 - balls_left + 1e-6)
    required_run_rate = (runs_left * 6) / (balls_left + 1e-6)

    # =========================
    # INPUT BUILD
    # =========================
    input_dict = {
        "runs_left": runs_left,
        "balls_left": balls_left,
        "wickets_left": wickets,
        "target": target,
        "current_run_rate": current_run_rate,
        "required_run_rate": required_run_rate
    }

    for col in model_columns:
        if col not in input_dict:
            input_dict[col] = 0

    input_dict[f"batting_team_{batting_team}"] = 1
    input_dict[f"bowling_team_{bowling_team}"] = 1
    input_dict[f"city_{city}"] = 1

    input_df = pd.DataFrame([input_dict])
    input_df = input_df[model_columns]

    # =========================
    # PREDICTION
    # =========================
    result = model.predict_proba(input_df)[0]

    batting_win = round(result[1] * 100, 2)
    bowling_win = round(result[0] * 100, 2)

    # =========================
    # RESULTS UI
    # =========================
    st.markdown("## 📊 Match Prediction Result")

    colA, colB = st.columns(2)

    with colA:
        st.metric(label="🏏 Batting Team Win %", value=f"{batting_win}%")

    with colB:
        st.metric(label="🎯 Bowling Team Win %", value=f"{bowling_win}%")

    # =========================
    # SIMPLE VISUAL BAR
    # =========================
    st.markdown("### 📈 Win Probability Visualization")

    chart_data = pd.DataFrame({
        "Team": [batting_team, bowling_team],
        "Probability": [batting_win, bowling_win]
    })

    st.bar_chart(chart_data.set_index("Team"))

    # =========================
    # MATCH SUMMARY
    # =========================
    st.markdown("### 🧠 Match Situation Summary")

    st.info(f"""
    • Runs Left: {runs_left}  
    • Balls Left: {balls_left}  
    • Required Run Rate: {round(required_run_rate,2)}  
    • Current Run Rate: {round(current_run_rate,2)}  
    """)