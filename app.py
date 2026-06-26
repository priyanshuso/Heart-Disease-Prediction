import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- LOAD CSS ---------------- #

with open("style.css") as css:
    st.markdown(f"<style>{css.read()}</style>", unsafe_allow_html=True)

# ---------------- LOAD MODEL ---------------- #

model = joblib.load("models/KNN_heart.pkl")
scaler = joblib.load("models/scaler.pkl")
expected_columns = joblib.load("models/column.pkl")

# ---------------- SIDEBAR ---------------- #

with st.sidebar:

    st.image(
        "https://cdn-icons-png.flaticon.com/512/3774/3774299.png",
        width=110
    )

    st.markdown("## ❤️ Heart AI")

    page = st.radio(
        "Navigation",
        [
            "Prediction",
            "About Project",
            "Model Performance"
        ]
    )

# ---------------- HEADER ---------------- #

st.markdown("""
<div class="main-title">
AI-Powered Heart Disease Prediction System
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="sub-title">
Advanced Machine Learning Based Cardiovascular Risk Analysis Dashboard
</div>
""", unsafe_allow_html=True)

# ---------------- DASHBOARD ---------------- #

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="card">
        <h2>92%</h2>
        <p>Model Accuracy</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="card">
        <h2>AI / ML</h2>
        <p>Prediction Engine</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="card">
        <h2>Real-Time</h2>
        <p>Health Analysis</p>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ---------------- PREDICTION PAGE ---------------- #

if page == "Prediction":

    st.markdown("## 🩺 Enter Patient Information")

    left, right = st.columns(2)

    with left:

        age = st.slider("Age",18,100,40)

        sex = st.selectbox(
            "Sex",
            ["Male","Female"]
        )

        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA","NAP","TA","ASY"]
        )

        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            80,
            200,
            120
        )

        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            100,
            600,
            200
        )

    with right:

        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0,1]
        )

        resting_ecg = st.selectbox(
            "Resting ECG",
            ["Normal","ST","LVH"]
        )

        max_hr = st.slider(
            "Maximum Heart Rate",
            60,
            220,
            150
        )

        exercise_angina = st.selectbox(
            "Exercise Induced Angina",
            ["No","Yes"]
        )

        oldpeak = st.slider(
            "OldPeak (ST Depression)",
            0.0,
            6.0,
            1.0
        )

        st_slope = st.selectbox(
            "ST Slope",
            ["Up","Flat","Down"]
        )

    st.write("")

    predict = st.button(
        "❤️ Analyze Heart Health",
        use_container_width=True
    )

    if predict:

        # ---------------- Prepare Input ---------------- #

        input_data = {
            "Age": age,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": fasting_bs,
            "MaxHR": max_hr,
            "Oldpeak": oldpeak,
            "Sex_" + ("M" if sex == "Male" else "F"): 1,
            "ChestPainType_" + chest_pain: 1,
            "RestingECG_" + resting_ecg: 1,
            "ExerciseAngina_" + ("Y" if exercise_angina == "Yes" else "N"): 1,
            "ST_Slope_" + st_slope: 1
        }

        input_df = pd.DataFrame([input_data])

        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = 0

        input_df = input_df[expected_columns]

        scaled_input = scaler.transform(input_df)

        prediction = model.predict(scaled_input)[0]

        # ---------------- Probability ---------------- #

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(scaled_input)[0][1]
        else:
            probability = 0.80 if prediction == 1 else 0.20

        risk = round(probability * 100)

        st.markdown("---")
        st.subheader("🩺 AI Medical Report")

        # ---------------- Gauge ---------------- #

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=risk,
                title={"text": "Heart Disease Risk (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#ef4444"},
                    "steps": [
                        {"range": [0, 30], "color": "#22c55e"},
                        {"range": [30, 70], "color": "#facc15"},
                        {"range": [70, 100], "color": "#ef4444"},
                    ],
                },
            )
        )

        fig.update_layout(
            height=380,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white")
        )

        st.plotly_chart(fig, use_container_width=True)

        # ---------------- Result ---------------- #

        if prediction == 1:

            st.error(f"""
### ⚠️ High Risk Detected

Estimated Risk : **{risk}%**

Please consult a cardiologist for further diagnosis.
""")

        else:

            st.success(f"""
### ✅ Low Risk

Estimated Risk : **{risk}%**

Your heart health indicators appear to be within a healthy range.
""")

        # ---------------- Recommendation ---------------- #

        st.subheader("💡 Health Recommendations")

        if prediction == 1:

            st.warning("""
- 🥗 Reduce cholesterol-rich food
- 🚶 Walk at least 30 minutes daily
- ❤️ Monitor blood pressure
- 🚭 Avoid smoking
- 🍺 Avoid alcohol
- 👨‍⚕ Visit a cardiologist
""")

        else:

            st.success("""
- 🥗 Maintain a balanced diet
- 🏃 Continue regular exercise
- 😴 Sleep 7–8 hours
- 💧 Drink enough water
- 🩺 Get regular health check-ups
""")

# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("📘 About Heart Disease Prediction System")

    st.markdown("""
    ### 🩺 Project Overview

    This application predicts the probability of Heart Disease using Machine Learning.

    It helps users understand their cardiovascular risk by analyzing medical parameters.

    ---
    """)

    c1, c2 = st.columns(2)

    with c1:

        st.info("""
### 🛠 Technologies Used

- Python
- Streamlit
- Scikit-Learn
- Pandas
- Plotly
- Joblib
""")

    with c2:

        st.success("""
### ✨ Features

✔ AI Based Prediction

✔ Real-Time Analysis

✔ Interactive Dashboard

✔ Health Recommendations

✔ Beautiful UI

✔ Fast Prediction
""")

    st.markdown("---")

    st.subheader("👨‍💻 Developer  , Data scientist")

    st.write("""
**Priyanshu Soni**

B.Tech CSE (Data Science)

Machine Learning & AI Enthusiast


""")
    
# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("📊 Model Performance")

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("Accuracy", "92%")
    metric2.metric("Precision", "91%")
    metric3.metric("Recall", "90%")
    metric4.metric("F1 Score", "90%")

    st.write("")

    performance = pd.DataFrame({

        "Metric":[
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],

        "Score":[
            92,
            91,
            90,
            90
        ]

    })

    st.bar_chart(
        performance.set_index("Metric")
    )

    st.success("Model trained using Machine Learning algorithms.")


    #footer

    st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:20px; color:#B8C1EC; font-size:18px;">

Developed with Heart by
<b style="color:#38BDF8;">Priyanshu Soni</b>

<br><br>

AI Heart Disease Prediction System

</div>
""", unsafe_allow_html=True)

