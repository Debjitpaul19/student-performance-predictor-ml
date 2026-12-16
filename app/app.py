from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained ML models
@st.cache_resource
def load_models():
    model1 = joblib.load(BASE_DIR / "models" / "student_model1.pkl")
    model2 = joblib.load(BASE_DIR / "models" / "student_model2.pkl")

    return model1, model2
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

model1, model2 = load_models()

st.title("🎓 Student Performance Predictor")

st.markdown(
    "### Predict student academic performance using Machine Learning."
)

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

st.header("Student Grade Prediction")

st.write(
    "Our application uses Machine Learning to estimate "
    "a student's final Mathematics grade (G3)."
)

st.success("Choose a model and enter student information below.")
st.caption("Developed as an AI/ML Portfolio Project.")
st.divider()

st.header("⚙️ Choose Prediction Model")

model_choice = st.radio(
    "How would you like to predict the student's final grade?",
    [
        "Model 1 – Without Previous Grades",
        "Model 2 – With Previous Grades"
    ]
)

if model_choice == "Model 1 – Without Previous Grades":
    st.info("This model uses student background and study-related information.")
else:
    st.info("This model also considers G1 and G2 examination grades.")

st.write("Selected:", model_choice)
st.divider()

st.header("👨‍🎓 Student Information")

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

st.header("📚 Family & Educational Information")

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

st.header("🏡 Lifestyle & Social Information")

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

    # Display result
    st.success("Prediction completed successfully!")

    st.subheader("🎯 Predicted Final Mathematics Grade")

    st.metric(
        label="Predicted G3 Grade",
        value=f"{predicted_grade:.2f} / 20"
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