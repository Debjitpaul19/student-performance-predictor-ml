# 🎓 Student Performance Predictor

A Machine Learning project that predicts students' final mathematics grades using academic, social, and personal information.

## 🚀 Project Overview

This project uses Linear Regression to predict students' final grades (G3) using the UCI Student Performance Dataset.

Two predictive models have been developed:

- **Model 1:** Predicts final grades without previous examination grades.
- **Model 2:** Predicts final grades using previous examination grades (G1 and G2).

## 🏗️ Project Architecture

```mermaid
flowchart TD
    A["UCI Student Performance Dataset"] --> B["Data Preprocessing"]
    B --> C["Feature Selection"]
    C --> D["Train-Test Split"]

    D --> E["Model 1: Without Previous Grades"]
    D --> F["Model 2: With Previous Grades"]

    E --> G["Linear Regression Pipeline"]
    F --> H["Linear Regression Pipeline"]

    G --> I["student_model1.pkl"]
    H --> J["student_model2.pkl"]

    I --> K["Streamlit Web Application"]
    J --> K

    K --> L["Student Input Form"]
    L --> M["Select Prediction Model"]
    M --> N["Predict Final Mathematics Grade"]
    N --> O["Results, Performance Indicator and Chart"]

## 🌐 Live Demo

Try the application here:

[Student Performance Predictor](https://student-performance-predictor-ml-19.streamlit.app/)

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Git & GitHub

## 📊 Dataset

Source: UCI Machine Learning Repository

Student Performance Dataset:
https://archive.ics.uci.edu/dataset/320/student+performance

- Records: 395
- Features: 33
- Target variable: G3

## 📈 Model Performance

| Evaluation Metric | Model 1 | Model 2 |
|---|---:|---:|
| MAE | 3.3953 | 1.6467 |
| MSE | 17.6037 | 5.6566 |
| R² Score | 0.1415 | 0.7241 |

Model 2 performs better on the held-out test set because it includes previous examination grades.

## 📁 Project Structure

```text
Student-Performance-Predictor/
├── app/
│   └── app.py
├── dataset/
├── models/
│   ├── student_model1.pkl
│   └── student_model2.pkl
├── notebooks/
├── requirements.txt
├── README.md
└── .gitignore
```

## 📊 Model Performance Comparison

| Evaluation Metric | Model 1 (Without G1, G2) | Model 2 (With G1, G2) |
|---|---:|---:|
| Mean Absolute Error (MAE) | 3.3953 | 1.6467 |
| Mean Squared Error (MSE) | 17.6037 | 5.6566 |
| R² Score | 0.1415 | 0.7241 |

### Key Observations

- Model 1 predicts grades using student demographic, family, academic and lifestyle information.
- Model 2 additionally uses previous mathematics grades (G1 and G2).
- Model 2 achieves lower prediction errors and a higher R² score.
- Previous academic performance is a strong predictor of final mathematics grades.

## ▶️ Run Locally

Clone the repository:

```bash
git clone https://github.com/Debjitpaul19/student-performance-predictor-ml.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app/app.py
```

## 🔮 Future Improvements

- Experiment with advanced regression algorithms.
- Improve prediction accuracy through hyperparameter tuning.
- Add more interactive data visualizations.
- Explore additional student performance datasets.
- Implement model comparison and evaluation features.

## 👨‍💻 Author

**Debjit Paul**

B.Tech CSE (Artificial Intelligence)

GitHub: https://github.com/Debjitpaul19

## 📸 Application Screenshots

### 🏠 Home Page
![Home Page](screenshots/home.png)

### 📝 Student Input Form
![Student Input Form](screenshots/input-form.png)

### 🎯 Prediction Results
![Prediction Results](screenshots/prediction-results.png)

## ⚠️ Limitations and Responsible Use

- Predictions are estimates and not guaranteed academic outcomes.
- The model is trained on the UCI Student Performance dataset, which contains a limited number of records.
- Model performance may vary for students from different educational backgrounds.
- Model 1 has limited predictive accuracy because it does not use previous grades.
- Predictions should not be used as the sole basis for academic decisions.
- Student information should be handled responsibly and privately.

This project is intended for educational and experimental purposes.