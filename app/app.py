from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)
# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained ML models
@st.cache_resource
def load_models():
    model1 = joblib.load(BASE_DIR / "models" / "student_model1.pkl")
    model2 = joblib.load(BASE_DIR / "models" / "student_model2.pkl")

    return model1, model2

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0f172a, #111827);
    color: #f8fafc;
}

h1 {
    color: #38bdf8;
    font-weight: 800;
}

h2, h3 {
    color: #e2e8f0;
}

p, label, span {
    color: #cbd5e1;
}

div[data-testid="stMetric"] {
    background: #1e293b;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #334155;
}

.stButton > button {
    background: linear-gradient(90deg, #2563eb, #06b6d4);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: bold;
}

.stButton > button:hover {
    border: 1px solid #38bdf8;
    color: white;
}

div[data-testid="stExpander"] {
    background: #1e293b;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

model1, model2 = load_models()

st.markdown("""
<div style="text-align: center; padding: 20px 0 10px 0;">

<h1 style="
    font-size: 42px;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
">
    🎓 Student Performance Predictor
</h1>

<p style="font-size: 17px; color: #94a3b8;">
    Machine Learning Powered Academic Performance Prediction
</p>

<p style="font-size: 14px; color: #64748b;">
    Predict final mathematics grades using student academic and lifestyle information.
</p>

</div>
""", unsafe_allow_html=True)

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Model 1")
    st.write("Predict final grades using student background and study-related information.")
    st.info("Prediction without previous examination grades.")

with col2:
    st.subheader("🤖 Model 2")
    st.write("Predict final grades using student information and previous examination grades.")
    st.success("Prediction with G1 and G2 grades.")

st.divider()

# ==============================
# MODEL PERFORMANCE DASHBOARD
# ==============================

st.divider()

st.header("📊 Model Performance Dashboard")

st.markdown(
    "Compare the performance of both Machine Learning models "
    "using standard evaluation metrics."
)

st.divider()

# Model Evaluation Metrics

st.subheader("📈 Model Evaluation Metrics")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Model 1")
    st.metric("Mean Absolute Error (MAE)", "3.3953")
    st.metric("Mean Squared Error (MSE)", "17.6037")
    st.metric("R² Score", "0.1415")

with col2:
    st.markdown("### Model 2")
    st.metric("Mean Absolute Error (MAE)", "1.6467")
    st.metric("Mean Squared Error (MSE)", "5.6566")
    st.metric("R² Score", "0.7241")

# Model Comparison Chart

st.subheader("📊 Model Performance Comparison")

performance_data = pd.DataFrame({
    "Model": ["Model 1", "Model 2"],
    "MAE": [3.3953, 1.6467],
    "MSE": [17.6037, 5.6566],
    "R2 Score": [0.1415, 0.7241]
})

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("#### MAE Comparison")
    st.bar_chart(performance_data.set_index("Model")["MAE"])

with chart_col2:
    st.markdown("#### R² Score Comparison")
    st.bar_chart(performance_data.set_index("Model")["R2 Score"])

st.markdown("#### MSE Comparison")
st.bar_chart(performance_data.set_index("Model")["MSE"])

# Model Performance Interpretation

st.subheader("🏆 Best Performing Model")

st.success(
    "Model 2 performs better than Model 1 across all three evaluation metrics."
)

st.markdown("""
**Why Model 2 performs better:**

- Model 2 uses previous examination grades (G1 and G2).
- Previous grades provide useful information about student academic performance.
- Model 2 has lower prediction errors.
- Model 2 has a higher R² score.

**Important:** Model 1 is useful when previous examination grades are unavailable.
""")

# =====================================
# MODEL INSIGHTS AND VISUALIZATIONS
# =====================================

st.divider()

st.header("🔍 Interactive Model Insights")

st.markdown(
    "Explore prediction accuracy and understand "
    "how both machine learning models perform."
)

# Actual vs Predicted
st.subheader("🎯 Actual vs Predicted Grades")

visual_col1, visual_col2 = st.columns(2)

with visual_col1:
    st.markdown("#### Model 1")
    st.image(
        BASE_DIR / "visualizations" / "model1_actual_vs_predicted.png",
        use_container_width=True
    )

with visual_col2:
    st.markdown("#### Model 2")
    st.image(
        BASE_DIR / "visualizations" / "model2_actual_vs_predicted.png",
        use_container_width=True
    )

# Residual Error Plots
st.subheader("📉 Residual Error Analysis")

residual_col1, residual_col2 = st.columns(2)

with residual_col1:
    st.markdown("#### Model 1 Residuals")
    st.image(
        BASE_DIR / "visualizations" / "model1_residual_plot.png",
        use_container_width=True
    )

with residual_col2:
    st.markdown("#### Model 2 Residuals")
    st.image(
        BASE_DIR / "visualizations" / "model2_residual_plot.png",
        use_container_width=True
    )

# Model explanations
st.divider()

st.subheader("🧠 Understanding the Models")

with st.expander("How does Model 1 work?"):
    st.write("""
    Model 1 predicts final mathematics grades without using
    previous examination grades (G1 and G2).

    It uses student information, family background,
    study habits and lifestyle-related features.

    **Best use:** When previous examination grades
    are unavailable.
    """)

with st.expander("How does Model 2 work?"):
    st.write("""
    Model 2 predicts final mathematics grades using
    previous examination grades (G1 and G2), along with
    other student information.

    Previous examination grades provide useful
    information about academic performance.

    **Best use:** When previous examination grades
    are available.
    """)

with st.expander("What are residuals?"):
    st.write("""
    A residual is the difference between an actual
    grade and a predicted grade.

    Residual = Actual Grade - Predicted Grade

    Residuals closer to zero generally indicate
    smaller prediction errors.
    """)

st.header("Student Grade Prediction")

st.write(
    "Our application uses Machine Learning to estimate "
    "a student's final Mathematics grade (G3)."
)

st.success("Choose a model and enter student information below.")
st.caption("Developed as an AI/ML Portfolio Project.")
st.divider()

st.header("⚙️ Choose Prediction Model")

st.subheader("🤖 Choose Your Prediction Model")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div style="
        background: #1e293b;
        padding: 20px;
        border-radius: 15px;
        border: 1px solid #38bdf8;
        min-height: 150px;
    ">
        <h3 style="color: #38bdf8;">📊 Model 1</h3>
        <h4>Without Previous Grades</h4>
        <p>Predicts final grades using student demographics,
        family background and lifestyle information.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style="
        background: #1e293b;
        padding: 20px;
        border-radius: 15px;
        border: 1px solid #818cf8;
        min-height: 150px;
    ">
        <h3 style="color: #818cf8;">🎯 Model 2</h3>
        <h4>With Previous Grades</h4>
        <p>Predicts final grades using student information
        along with first and second period grades.</p>
    </div>
    """, unsafe_allow_html=True)

model_choice = st.radio(
    "Select your prediction model:",
    [
        "Model 1 – Without Previous Grades",
        "Model 2 – With Previous Grades"
    ],
    horizontal=True
)

st.divider()

if model_choice == "Model 1 – Without Previous Grades":
    st.info("This model uses student background and study-related information.")
else:
    st.info("This model also considers G1 and G2 examination grades.")

st.write("Selected:", model_choice)
st.divider()

st.markdown("""
<div style="
    background: #1e293b;
    padding: 15px 20px;
    border-radius: 12px;
    border-left: 5px solid #38bdf8;
    margin-bottom: 20px;
">
    <h2 style="margin: 0; color: #38bdf8;">
        👨‍🎓 Student Information
    </h2>
    <p style="margin: 5px 0 0 0; color: #94a3b8;">
        Enter the student's basic demographic and educational details.
    </p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    school = st.selectbox("School", ["GP", "MS"])
    sex = st.selectbox(
        "Gender",
        ["F", "M"],
        format_func=lambda x: "Female" if x == "F" else "Male"
    )
    age = st.slider("Age", 15, 22, 17)

with col2:
    address = st.selectbox(
        "Address Type",
        ["U", "R"],
        format_func=lambda x: "Urban" if x == "U" else "Rural"
    )
    famsize = st.selectbox("Family Size", ["LE3", "GT3"])
    Pstatus = st.selectbox("Parents' Status", ["T", "A"])

with col3:
    Medu = st.selectbox("Mother's Education", [0, 1, 2, 3, 4])
    Fedu = st.selectbox("Father's Education", [0, 1, 2, 3, 4])
    guardian = st.selectbox(
        "Guardian",
        ["mother", "father", "other"]
    )

st.success("Basic student information form created!")
st.divider()

st.markdown("""
<div style="
    background: #1e293b;
    padding: 15px 20px;
    border-radius: 12px;
    border-left: 5px solid #818cf8;
    margin: 25px 0 20px 0;
">
    <h2 style="margin: 0; color: #818cf8;">
        📚 Family & Education
    </h2>
    <p style="margin: 5px 0 0 0; color: #94a3b8;">
        Provide information about the student's family and educational background.
    </p>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    Mjob = st.selectbox(
        "Mother's Job",
        ["teacher", "health", "services", "at_home", "other"]
    )

    Fjob = st.selectbox(
        "Father's Job",
        ["teacher", "health", "services", "at_home", "other"]
    )

    reason = st.selectbox(
        "Reason for Choosing School",
        ["home", "reputation", "course", "other"]
    )

    studytime = st.selectbox(
        "Weekly Study Time",
        [1, 2, 3, 4],
        format_func=lambda x: {
            1: "< 2 hours",
            2: "2–5 hours",
            3: "5–10 hours",
            4: "> 10 hours"
        }[x]
    )

with col2:
    schoolsup = st.selectbox(
        "Extra Educational Support",
        ["yes", "no"]
    )

    famsup = st.selectbox(
        "Family Educational Support",
        ["yes", "no"]
    )

    paid = st.selectbox(
        "Extra Paid Classes",
        ["yes", "no"]
    )

    failures = st.selectbox(
        "Past Class Failures",
        [0, 1, 2, 3]
    )

st.success("Family and educational information added!")
st.divider()

st.markdown("""
<div style="
    background: #1e293b;
    padding: 15px 20px;
    border-radius: 12px;
    border-left: 5px solid #22c55e;
    margin: 25px 0 20px 0;
">
    <h2 style="margin: 0; color: #22c55e;">
        🌱 Lifestyle & Personal Habits
    </h2>
    <p style="margin: 5px 0 0 0; color: #94a3b8;">
        Enter details about the student's daily habits and social activities.
    </p>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    activities = st.selectbox("Participates in Extracurricular Activities", ["yes", "no"])
    nursery = st.selectbox("Attended Nursery School", ["yes", "no"])
    higher = st.selectbox("Wants Higher Education", ["yes", "no"])
    internet = st.selectbox("Internet Access at Home", ["yes", "no"])
    romantic = st.selectbox("In a Romantic Relationship", ["yes", "no"])

with col2:
    traveltime = st.selectbox("Travel Time to School", [1, 2, 3, 4])
    famrel = st.slider("Family Relationship Quality", 1, 5, 3)
    freetime = st.slider("Free Time After School", 1, 5, 3)
    goout = st.slider("Going Out with Friends", 1, 5, 3)
    health = st.slider("Current Health Status", 1, 5, 3)

st.success("Lifestyle and social information added!")
st.divider()

st.header("📈 Additional Student Information")

col1, col2 = st.columns(2)

with col1:
    Dalc = st.slider("Workday Alcohol Consumption", 1, 5, 1)
    Walc = st.slider("Weekend Alcohol Consumption", 1, 5, 1)
    absences = st.number_input(
        "Number of School Absences",
        min_value=0,
        max_value=100,
        value=0
    )

with col2:
    if model_choice == "Model 2 – With Previous Grades":
        G1 = st.slider("First Period Grade (G1)", 0, 20, 10)
        G2 = st.slider("Second Period Grade (G2)", 0, 20, 10)
    else:
        st.info("Previous examination grades are not required for Model 1.")

st.success("All student input sections have been created!")
st.divider()

st.header("🔮 Predict Student Performance")

if st.button("Predict Final Grade", type="primary"):

    input_data = {
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences
    }

    if model_choice == "Model 2 – With Previous Grades":
        input_data["G1"] = G1
        input_data["G2"] = G2

    input_df = pd.DataFrame([input_data])

    # Select the trained model
    if model_choice == "Model 1 – Without Previous Grades":
        selected_model = model1
    else:
        selected_model = model2

   # Generate prediction
    predicted_grade = selected_model.predict(input_df)[0]

   # Restrict prediction to valid grade range (0–20)
    predicted_grade = max(0, min(float(predicted_grade), 20))

    # Downloadable Prediction Report

    report_df = input_df.copy()

    report_df["Selected Model"] = model_choice
    report_df["Predicted Final Grade"] = round(
        float(predicted_grade), 2
    )

    report_df["Maximum Marks"] = 20

    st.download_button(
        label="📥 Download Prediction Report",
        data=report_df.to_csv(index=False),
        file_name="student_prediction_report.csv",
        mime="text/csv"
    )

    # Display result
    st.success("Prediction completed successfully!")

    st.markdown("""
    <div style="
        background: #1e293b;
        padding: 20px;
        border-radius: 15px;
        border: 1px solid #38bdf8;
        margin-top: 20px;
    ">
        <h2 style="color: #38bdf8; text-align: center;">
            🎯 Prediction Results
        </h2>
        <p style="color: #94a3b8; text-align: center;">
            Predicted Final Mathematics Grade
        </p>
    </div>
    """, unsafe_allow_html=True)

    result_col1, result_col2, result_col3 = st.columns([1, 2, 1])

    with result_col2:

        st.metric(
            label="Predicted G3 Grade",
            value=f"{predicted_grade:.2f} / 20"
        )

        st.write("### 📊 Grade Performance Indicator")

        grade_percentage = max(0, min(predicted_grade / 20, 1))

        st.progress(grade_percentage)

        st.caption(
            f"Predicted grade: {grade_percentage * 100:.1f}% of maximum marks."
        )

        st.markdown("### 📈 Grade Interpretation")

        grade_data = pd.DataFrame({
            "Category": ["Predicted Grade", "Remaining Marks"],
            "Marks": [
                max(0, min(predicted_grade, 20)),
                20 - max(0, min(predicted_grade, 20))
            ]
        })

        st.bar_chart(
            grade_data.set_index("Category"),
            horizontal=True
        )

    # Display performance category
    if predicted_grade >= 15:
        st.success("Excellent Performance 🌟")
    elif predicted_grade >= 12:
        st.info("Good Performance 👍")
    elif predicted_grade >= 10:
        st.warning("Average Performance 📚")
    else:
        st.error("Needs Academic Improvement 💪")

    with st.expander("View Student Input Data"):
        st.dataframe(input_df)
