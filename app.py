
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -------------------------------
# LOAD MODEL
# -------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "predictive_maintenance_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------
st.set_page_config(
    page_title="Predictive Maintenance | AI Dashboard",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# CUSTOM CSS
# -------------------------------
st.markdown("""
<style>
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }

    [data-testid="stSidebar"] {
        background-color: #111c30;
    }

    div[data-testid="stMetric"] {
        background-color: #17243a;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #293b55;
    }

    .main-title {
        font-size: 32px;
        font-weight: 700;
        color: #f8fafc;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 15px;
    }

    .section-title {
        font-size: 21px;
        font-weight: 600;
        margin-top: 15px;
    }

    .status-box {
        background-color: #17243a;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------
# HEADER
# -------------------------------
st.markdown(
    '<div class="main-title">⚙️ Intelligent Predictive Maintenance</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered industrial machine health monitoring and failure prediction</div>',
    unsafe_allow_html=True
)

st.divider()

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.title("⚙️ Machine Controls")
st.sidebar.caption("Configure machine operating parameters")

machine_type = st.sidebar.selectbox(
    "Machine Type",
    ["L", "M", "H"]
)

air_temp = st.sidebar.slider(
    "Air Temperature (K)", 295.0, 310.0, 300.0, 0.5
)

process_temp = st.sidebar.slider(
    "Process Temperature (K)", 305.0, 320.0, 310.0, 0.5
)

rotational_speed = st.sidebar.slider(
    "Rotational Speed (rpm)", 1000, 3000, 1500, 10
)

torque = st.sidebar.slider(
    "Torque (Nm)", 10.0, 80.0, 40.0, 0.5
)

tool_wear = st.sidebar.slider(
    "Tool Wear (min)", 0, 250, 100
)

st.sidebar.divider()

predict_button = st.sidebar.button(
    "🔍 Analyze Machine Health",
    use_container_width=True,
    type="primary"
)

# -------------------------------
# MACHINE DATA
# -------------------------------
input_data = pd.DataFrame([{
    "Type": machine_type,
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": rotational_speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear
}])

# -------------------------------
# PREDICTION
# -------------------------------
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if predict_button:

    prediction = int(model.predict(input_data)[0])

    probability = float(
        model.predict_proba(input_data)[0][1]
    )

    st.session_state.prediction_result = {
        "prediction": prediction,
        "probability": probability,
        "input_data": input_data.copy()
    }

# -------------------------------
# DASHBOARD
# -------------------------------
result = st.session_state.prediction_result

if result is None:

    st.info(
        "👈 Configure machine parameters in the sidebar "
        "and click Analyze Machine Health to start."
    )

    st.subheader("How the system works")

    col1, col2, col3 = st.columns(3)

    col1.markdown("### 📥")
    col1.write("**1. Input Parameters**")
    col1.caption("Enter machine operating and sensor values.")

    col2.markdown("### 🤖")
    col2.write("**2. AI Analysis**")
    col2.caption("Machine learning model evaluates failure probability.")

    col3.markdown("### 📊")
    col3.write("**3. Health Monitoring**")
    col3.caption("View machine condition and maintenance recommendations.")

else:

    prediction = result["prediction"]
    probability = result["probability"]
    saved_input = result["input_data"]

    risk_percentage = probability * 100
    normal_percentage = (1 - probability) * 100

    # -------------------------------
    # RISK CLASSIFICATION
    # -------------------------------
    if risk_percentage < 20:
        risk_level = "LOW"
        status_color = "green"
        recommendation = "Continue normal machine operation and routine monitoring."

    elif risk_percentage < 50:
        risk_level = "MODERATE"
        status_color = "orange"
        recommendation = "Schedule a machine inspection and monitor sensor readings."

    else:
        risk_level = "HIGH"
        status_color = "red"
        recommendation = "Prioritize machine inspection and evaluate maintenance requirements."

    # -------------------------------
    # TOP METRICS
    # -------------------------------
    st.markdown("### 📊 Machine Health Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Failure Probability",
        f"{risk_percentage:.2f}%"
    )

    col2.metric(
        "Normal Operation",
        f"{normal_percentage:.2f}%"
    )

    col3.metric(
        "Risk Level",
        risk_level
    )

    col4.metric(
        "Machine Type",
        machine_type
    )

    st.divider()

    # -------------------------------
    # TABS
    # -------------------------------
    tab1, tab2, tab3 = st.tabs([
        "📊 Health Overview",
        "🔬 Machine Diagnostics",
        "🛠️ Maintenance Insights"
    ])

    # -------------------------------
    # TAB 1: OVERVIEW
    # -------------------------------
    with tab1:

        left, right = st.columns([1, 1])

        with left:

            st.subheader("Machine Health Status")

            if prediction == 1:
                st.error("⚠️ Machine Failure Predicted")
            else:
                st.success("✅ No Machine Failure Predicted")

            st.markdown(
                f"**Risk classification:** :{status_color}[{risk_level}]"
            )

            st.write("Failure Probability")
            st.progress(float(probability))

            st.caption(
                f"{risk_percentage:.2f}% predicted failure probability"
            )

            st.info(recommendation)

        with right:

            st.subheader("Failure Probability Distribution")

            probability_data = pd.DataFrame({
                "Category": [
                    "Normal Operation",
                    "Machine Failure"
                ],
                "Probability (%)": [
                    normal_percentage,
                    risk_percentage
                ]
            })

            st.bar_chart(
                probability_data.set_index("Category"),
                horizontal=True
            )

        st.divider()

        st.subheader("Operating Parameters")

        c1, c2, c3 = st.columns(3)

        c1.metric("Air Temperature", f"{air_temp} K")
        c2.metric("Process Temperature", f"{process_temp} K")
        c3.metric("Rotational Speed", f"{rotational_speed} rpm")

        c1.metric("Torque", f"{torque} Nm")
        c2.metric("Tool Wear", f"{tool_wear} min")
        c3.metric("Machine Type", machine_type)

    # -------------------------------
    # TAB 2: DIAGNOSTICS
    # -------------------------------
    with tab2:

        st.subheader("Machine Parameter Diagnostics")

        diagnostics = pd.DataFrame({
            "Parameter": [
                "Air Temperature",
                "Process Temperature",
                "Rotational Speed",
                "Torque",
                "Tool Wear"
            ],
            "Current Value": [
                air_temp,
                process_temp,
                rotational_speed,
                torque,
                tool_wear
            ],
            "Unit": [
                "K", "K", "rpm", "Nm", "min"
            ]
        })

        st.dataframe(
            diagnostics,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Temperature Difference")

        temperature_difference = process_temp - air_temp

        st.metric(
            "Process - Air Temperature",
            f"{temperature_difference:.2f} K"
        )

        st.subheader("Machine Input Data")

        st.dataframe(
            saved_input,
            use_container_width=True,
            hide_index=True
        )

    # -------------------------------
    # TAB 3: MAINTENANCE
    # -------------------------------
    with tab3:

        st.subheader("AI Maintenance Insights")

        if prediction == 1:
            st.error("Potential machine failure detected.")

        else:
            st.success("The model did not predict machine failure.")

        st.markdown("### Recommended Actions")

        st.write(f"**Risk level:** {risk_level}")

        st.write(f"**Recommendation:** {recommendation}")

        if tool_wear > 200:
            st.warning(
                "High tool wear detected. Inspect the tool condition."
            )

        if torque > 60:
            st.warning(
                "High torque reading. Inspect the machine load and operating conditions."
            )

        if rotational_speed > 2500:
            st.warning(
                "High rotational speed. Verify operating limits."
            )

        st.caption(
            "Recommendations are rule-based suggestions, not confirmed fault diagnoses."
        )

    st.divider()

    # -------------------------------
    # EXPORT REPORT
    # -------------------------------
    st.subheader("📥 Export Prediction Report")

    report = pd.DataFrame({
        "Parameter": [
            "Machine Type",
            "Air Temperature (K)",
            "Process Temperature (K)",
            "Rotational Speed (rpm)",
            "Torque (Nm)",
            "Tool Wear (min)",
            "Failure Probability (%)",
            "Normal Operation (%)",
            "Prediction",
            "Risk Level",
            "Recommendation"
        ],
        "Value": [
            machine_type,
            air_temp,
            process_temp,
            rotational_speed,
            torque,
            tool_wear,
            round(risk_percentage, 2),
            round(normal_percentage, 2),
            "Failure Predicted" if prediction == 1 else "No Failure Predicted",
            risk_level,
            recommendation
        ]
    })

    st.download_button(
        "⬇️ Download Machine Health Report",
        data=report.to_csv(index=False).encode("utf-8"),
        file_name="machine_health_report.csv",
        mime="text/csv"
    )

st.divider()

st.caption(
    "Intelligent Predictive Maintenance System | "
    "Machine Learning Based Failure Prediction"
)
