
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent


# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_models():
    model1 = joblib.load(BASE_DIR / "models" / "student_model1.pkl")
    model2 = joblib.load(BASE_DIR / "models" / "student_model2.pkl")
    return model1, model2


model1, model2 = load_models()


# ==========================================
# 3. CUSTOM STYLING
# ==========================================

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


# ==========================================
# 4. APPLICATION HEADER
# ==========================================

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
    Estimate final Mathematics examination scores using
    student background, study habits and previous results.
</p>

</div>
""", unsafe_allow_html=True)

st.divider()


# ==========================================
# 5. INTRODUCTION
# ==========================================

st.header("🤖 Choose Your Prediction Method")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Model 1 – Basic Prediction")
    st.write(
        "Estimates the final examination score using "
        "student background, family information, study "
        "habits and lifestyle."
    )
    st.info("Previous examination scores are not required.")

with col2:
    st.subheader("🎯 Model 2 – Advanced Prediction")
    st.write(
        "Estimates the final examination score using "
        "the same information along with previous "
        "examination results."
    )
    st.success("Requires first and second examination scores.")

st.divider()


# ==========================================
# 6. MODEL PERFORMANCE DASHBOARD
# ==========================================

st.header("📊 Model Performance Dashboard")

st.write(
    "Compare the evaluation results of both trained "
    "Machine Learning models."
)

st.subheader("📈 Evaluation Metrics")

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

st.caption(
    "Lower MAE and MSE indicate smaller prediction errors. "
    "A higher R² score indicates better explanatory performance."
)

performance_data = pd.DataFrame({
    "Model": ["Model 1", "Model 2"],
    "MAE": [3.3953, 1.6467],
    "MSE": [17.6037, 5.6566],
    "R2 Score": [0.1415, 0.7241]
})

st.subheader("📊 Model Comparison")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("#### Mean Absolute Error")
    st.bar_chart(
        performance_data.set_index("Model")["MAE"]
    )

with chart_col2:
    st.markdown("#### R² Score")
    st.bar_chart(
        performance_data.set_index("Model")["R2 Score"]
    )

st.markdown("#### Mean Squared Error")
st.bar_chart(
    performance_data.set_index("Model")["MSE"]
)

st.subheader("🏆 Model Performance Summary")

st.success(
    "Model 2 achieved lower prediction errors and a higher "
    "R² score on the evaluation dataset."
)

st.write("""
Model 2 uses the student's previous examination scores,
which provide additional information for estimating
the final examination score.

Model 1 remains useful when previous examination
scores are unavailable.

The models use different input information, so their
performance should be interpreted accordingly.
""")

st.divider()


# ==========================================
# 7. MODEL VISUALIZATIONS
# ==========================================

st.header("🔍 Model Insights and Visualizations")

st.write(
    "Explore how the models performed during testing."
)

st.subheader("🎯 Actual Scores vs Predicted Scores")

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

st.subheader("📉 Prediction Error Analysis")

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

with st.expander("How does Model 1 work?"):
    st.write("""
    Model 1 estimates the final Mathematics examination
    score without using previous examination results.

    It considers personal background, family information,
    study habits and lifestyle.

    Use this model when previous examination scores
    are unavailable.
    """)

with st.expander("How does Model 2 work?"):
    st.write("""
    Model 2 uses the same student information as Model 1,
    along with the first and second examination scores.

    These previous results provide additional academic
    information for predicting the final score.

    Use this model when previous examination scores
    are available.
    """)

with st.expander("What are residuals?"):
    st.write("""
    A residual is the difference between the actual
    examination score and the predicted score.

    Residual = Actual Score - Predicted Score

    Residuals closer to zero generally indicate
    smaller prediction errors.
    """)

st.divider()


# ==========================================
# 8. SELECT PREDICTION MODEL
# ==========================================

st.header("⚙️ Student Performance Prediction")

st.write(
    "Select a prediction method and complete the "
    "questions below."
)

model_choice = st.radio(
    "Which prediction method would you like to use?",
    [
        "Model 1 – Without Previous Grades",
        "Model 2 – With Previous Grades"
    ],
    horizontal=True
)

if model_choice == "Model 1 – Without Previous Grades":
    st.info(
        "You do not need to provide previous examination scores."
    )
else:
    st.info(
        "You will also be asked to enter the first and "
        "second examination scores."
    )

st.divider()


# ==========================================
# 9. STUDENT INFORMATION
# ==========================================

st.subheader("👨‍🎓 1. Student Information")

st.caption(
    "Provide basic personal, family and educational background."
)

col1, col2, col3 = st.columns(3)

with col1:

    school = st.selectbox(
        "Which school does the student attend?",
        ["GP", "MS"],
        format_func=lambda x: {
            "GP": "Gabriel Pereira School",
            "MS": "Mousinho da Silveira School"
        }[x]
    )

    sex = st.selectbox(
        "What is the student's gender?",
        ["F", "M"],
        format_func=lambda x: {
            "F": "Female",
            "M": "Male"
        }[x]
    )

    age = st.slider(
        "What is the student's age?",
        15, 22, 17
    )

with col2:

    address = st.selectbox(
        "Where does the student live?",
        ["U", "R"],
        format_func=lambda x: {
            "U": "Urban Area (City or Town)",
            "R": "Rural Area (Village or Countryside)"
        }[x]
    )

    famsize = st.selectbox(
        "How many members are in the student's family?",
        ["LE3", "GT3"],
        format_func=lambda x: {
            "LE3": "3 or fewer members",
            "GT3": "More than 3 members"
        }[x]
    )

    Pstatus = st.selectbox(
        "What is the living arrangement of the parents?",
        ["T", "A"],
        format_func=lambda x: {
            "T": "Living together",
            "A": "Living separately"
        }[x]
    )

with col3:

    education_options = {
        0: "No formal education",
        1: "Primary education (up to Grade 4)",
        2: "Middle school (Grades 5–9)",
        3: "Secondary education",
        4: "Higher education (College/University)"
    }

    Medu = st.selectbox(
        "What is the mother's education level?",
        [0, 1, 2, 3, 4],
        format_func=lambda x: education_options[x]
    )

    Fedu = st.selectbox(
        "What is the father's education level?",
        [0, 1, 2, 3, 4],
        format_func=lambda x: education_options[x]
    )

    guardian = st.selectbox(
        "Who is the student's main guardian?",
        ["mother", "father", "other"],
        format_func=lambda x: {
            "mother": "Mother",
            "father": "Father",
            "other": "Other Guardian"
        }[x]
    )

st.divider()


# ==========================================
# 10. FAMILY AND EDUCATION
# ==========================================

st.subheader("📚 2. Family and Education")

st.caption(
    "Provide information about parental occupations, "
    "educational support and study habits."
)

col1, col2 = st.columns(2)

job_options = {
    "teacher": "Teacher / Education",
    "health": "Healthcare",
    "services": "Services",
    "at_home": "Homemaker",
    "other": "Other Occupation"
}

with col1:

    Mjob = st.selectbox(
        "What is the mother's occupation?",
        ["teacher", "health", "services", "at_home", "other"],
        format_func=lambda x: job_options[x]
    )

    Fjob = st.selectbox(
        "What is the father's occupation?",
        ["teacher", "health", "services", "at_home", "other"],
        format_func=lambda x: job_options[x]
    )

    reason = st.selectbox(
        "What was the main reason for choosing this school?",
        ["home", "reputation", "course", "other"],
        format_func=lambda x: {
            "home": "Close to Home",
            "reputation": "School Reputation",
            "course": "Available Courses",
            "other": "Other Reason"
        }[x]
    )

    studytime = st.selectbox(
        "How many hours does the student study per week?",
        [1, 2, 3, 4],
        format_func=lambda x: {
            1: "Less than 2 hours",
            2: "2 to 5 hours",
            3: "5 to 10 hours",
            4: "More than 10 hours"
        }[x]
    )

with col2:

    schoolsup = st.selectbox(
        "Does the student receive extra educational support at school?",
        ["yes", "no"],
        format_func=lambda x: "Yes" if x == "yes" else "No"
    )

    famsup = st.selectbox(
        "Does the student receive educational support from family?",
        ["yes", "no"],
        format_func=lambda x: "Yes" if x == "yes" else "No"
    )

    paid = st.selectbox(
        "Does the student attend additional paid classes?",
        ["yes", "no"],
        format_func=lambda x: "Yes" if x == "yes" else "No"
    )

    failures = st.selectbox(
        "How many previous classes has the student failed?",
        [0, 1, 2, 3],
        format_func=lambda x: {
            0: "No previous failures",
            1: "1 previous failure",
            2: "2 previous failures",
            3: "3 or more previous failures"
        }[x]
    )

st.divider()


# ==========================================
# 11. LIFESTYLE AND PERSONAL HABITS
# ==========================================

st.subheader("🌱 3. Lifestyle and Personal Habits")

st.caption(
    "Provide information about daily activities, "
    "social habits and personal well-being."
)

col1, col2 = st.columns(2)

with col1:

    activities = st.selectbox(
        "Does the student participate in extracurricular activities?",
        ["yes", "no"],
        format_func=lambda x: "Yes" if x == "yes" else "No"
    )

    nursery = st.selectbox(
        "Did the student attend nursery or preschool?",
        ["yes", "no"],
        format_func=lambda x: "Yes" if x == "yes" else "No"
    )

    higher = st.selectbox(
        "Does the student want to pursue higher education?",
        ["yes", "no"],
        format_func=lambda x: "Yes" if x == "yes" else "No"
    )

    internet = st.selectbox(
        "Does the student have internet access at home?",
        ["yes", "no"],
        format_func=lambda x: "Yes" if x == "yes" else "No"
    )

    romantic = st.selectbox(
        "Is the student currently in a romantic relationship?",
        ["yes", "no"],
        format_func=lambda x: "Yes" if x == "yes" else "No"
    )

with col2:

    traveltime = st.selectbox(
        "How long does the student usually take to reach school?",
        [1, 2, 3, 4],
        format_func=lambda x: {
            1: "Less than 15 minutes",
            2: "15 to 30 minutes",
            3: "30 minutes to 1 hour",
            4: "More than 1 hour"
        }[x]
    )

    famrel = st.slider(
        "How would the student rate their family relationships?",
        1, 5, 3,
        help="1 = Very poor, 5 = Excellent"
    )

    freetime = st.slider(
        "How much free time does the student have after school?",
        1, 5, 3,
        help="1 = Very little, 5 = A lot"
    )

    goout = st.slider(
        "How often does the student go out with friends?",
        1, 5, 3,
        help="1 = Very rarely, 5 = Very frequently"
    )

    health = st.slider(
        "How would the student rate their current health?",
        1, 5, 3,
        help="1 = Very poor, 5 = Very good"
    )

st.divider()


# ==========================================
# 12. ADDITIONAL STUDENT INFORMATION
# ==========================================

st.subheader("📈 4. Additional Student Information")

st.caption(
    "Provide information about personal habits, attendance "
    "and previous examination results."
)

col1, col2 = st.columns(2)

with col1:

    Dalc = st.slider(
        "Alcohol consumption on weekdays",
        1, 5, 1,
        help="1 = Very low, 5 = Very high"
    )

    Walc = st.slider(
        "Alcohol consumption on weekends",
        1, 5, 1,
        help="1 = Very low, 5 = Very high"
    )

    absences = st.number_input(
        "How many school days has the student been absent?",
        min_value=0,
        max_value=100,
        value=0,
        step=1
    )

with col2:

    if model_choice == "Model 2 – With Previous Grades":

        G1 = st.slider(
            "What was the student's first examination score?",
            0, 20, 10,
            help="Enter the first examination score out of 20."
        )

        G2 = st.slider(
            "What was the student's second examination score?",
            0, 20, 10,
            help="Enter the second examination score out of 20."
        )

    else:
        st.info(
            "Previous examination scores are not required "
            "for the selected prediction method."
        )

st.divider()


# ==========================================
# 13. PREDICTION
# ==========================================

st.header("🔮 Generate Prediction")

st.write(
    "After completing the questions, click below to "
    "estimate the student's final Mathematics score."
)

if st.button("🎯 Predict Final Examination Score", type="primary"):

    # Keep the original feature names used during model training.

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

    # Add previous examination scores for Model 2.

    if model_choice == "Model 2 – With Previous Grades":
        input_data["G1"] = G1
        input_data["G2"] = G2

    input_df = pd.DataFrame([input_data])

    # Select the appropriate trained model.

    if model_choice == "Model 1 – Without Previous Grades":
        selected_model = model1
    else:
        selected_model = model2

    # Generate prediction.

    predicted_grade = selected_model.predict(input_df)[0]

    # Keep the displayed score within the valid 0–20 range.

    predicted_grade = max(
        0,
        min(float(predicted_grade), 20)
    )

    # ======================================
    # DOWNLOADABLE REPORT
    # ======================================

    report_df = input_df.copy()

    report_df["Selected Model"] = model_choice
    report_df["Predicted Final Grade"] = round(
        predicted_grade, 2
    )
    report_df["Maximum Marks"] = 20

    st.download_button(
        label="📥 Download Prediction Report",
        data=report_df.to_csv(index=False),
        file_name="student_prediction_report.csv",
        mime="text/csv"
    )

    # ======================================
    # DISPLAY RESULTS
    # ======================================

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
            Estimated Final Mathematics Examination Score
        </p>
    </div>
    """, unsafe_allow_html=True)

    result_col1, result_col2, result_col3 = st.columns([1, 2, 1])

    with result_col2:

        st.metric(
            label="Predicted Final Score",
            value=f"{predicted_grade:.2f} / 20"
        )

        st.write("### 📊 Performance Indicator")

        grade_percentage = predicted_grade / 20

        st.progress(grade_percentage)

        st.caption(
            f"Predicted score: {grade_percentage * 100:.1f}% "
            "of the maximum marks."
        )

        st.markdown("### 📈 Score Breakdown")

        grade_data = pd.DataFrame({
            "Category": [
                "Predicted Score",
                "Remaining Marks"
            ]
        }
                                 )
