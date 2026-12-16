# 🎓 Student Performance Predictor

A Machine Learning-based web application that predicts students' final mathematics grades using academic, demographic, family, and lifestyle information.

The project uses Linear Regression to build two prediction models and provides an interactive interface developed with Streamlit.

## 🌐 Live Demo

Try the deployed application:

[Student Performance Predictor](https://student-performance-predictor-ml-19.streamlit.app/)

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
```

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Git and GitHub

## 📊 Dataset

**Source:** [UCI Machine Learning Repository – Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance)

Dataset details:

- Total Records: 395
- Total Features: 33
- Target Variable: G3
- Prediction Type: Regression

The dataset contains student information, including academic performance, family background, study habits, and lifestyle factors.

## 🤖 Machine Learning Models

Two Linear Regression models have been developed.

### Model 1 – Without Previous Grades

- Uses 30 input features.
- Does not use previous examination grades (G1 and G2).
- Predicts final mathematics grade using student demographic, family, academic, and lifestyle information.

### Model 2 – With Previous Grades

- Uses 32 input features.
- Includes previous examination grades (G1 and G2).
- Generally provides more accurate predictions by considering previous academic performance.

## 📈 Model Performance Comparison

Both models were evaluated using an 80:20 train-test split.

| Evaluation Metric | Model 1 | Model 2 |
|---|---:|---:|
| Mean Absolute Error (MAE) | 3.3953 | 1.6467 |
| Mean Squared Error (MSE) | 17.6037 | 5.6566 |
| R² Score | 0.1415 | 0.7241 |

### Key Observations

- Model 1 predicts grades without previous examination results.
- Model 2 includes G1 and G2 as additional input features.
- Model 2 achieves lower prediction errors and a higher R² score.
- Previous academic performance is an important predictor of final mathematics grades.

## 📸 Application Screenshots

### 🏠 Home Page

![Home Page](screenshots/home.png)

### 📝 Student Input Form

![Student Input Form](screenshots/input-form.png)

### 🎯 Prediction Results

![Prediction Results](screenshots/prediction-results.png)

## 📊 Model Visualizations

### Model 1 – Actual vs Predicted Grades
![Model 1 Actual vs Predicted](visualizations/model1_actual_vs_predicted.png)

### Model 2 – Actual vs Predicted Grades
![Model 2 Actual vs Predicted](visualizations/model2_actual_vs_predicted.png)

### Model Performance Comparison
![Model Performance Comparison](visualizations/model_performance_comparison.png)

### Model 1 – Residual Error Plot
![Model 1 Residual Plot](visualizations/model1_residual_plot.png)

### Model 2 – Residual Error Plot
![Model 2 Residual Plot](visualizations/model2_residual_plot.png)

## 📁 Project Structure

```text
Student-Performance-Predictor/
│
├── app/
│   └── app.py
│
├── dataset/
│
├── notebooks/
│
├── models/
│   ├── student_model1.pkl
│   └── student_model2.pkl
│
├── screenshots/
│   ├── home.png
│   ├── input-form.png
│   └── prediction-results.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Debjitpaul19/student-performance-predictor-ml.git
```

### 2. Navigate to the Project Directory

```bash
cd student-performance-predictor-ml
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
python -m streamlit run app/app.py
```

The application will open in your browser.

## 🔮 Future Improvements

- Experiment with advanced regression algorithms.
- Improve prediction accuracy through hyperparameter tuning.
- Add more interactive data visualizations.
- Explore additional student performance datasets.
- Implement model comparison and evaluation features.

## ⚠️ Limitations and Responsible Use

- Predictions are estimates and not guaranteed academic outcomes.
- The model is trained on a dataset containing a limited number of student records.
- Model performance may vary for students from different educational backgrounds.
- Model 1 has limited predictive accuracy because it does not use previous grades.
- Predictions should not be used as the sole basis for academic decisions.
- Student information should be handled responsibly and privately.

This project is intended for educational and experimental purposes.

## 👨‍💻 Author

**Debjit Paul**

B.Tech Computer Science and Engineering (Artificial Intelligence)

GitHub: [Debjitpaul19](https://github.com/Debjitpaul19)

Project Repository: [Student Performance Predictor](https://github.com/Debjitpaul19/student-performance-predictor-ml)

---

⭐ If you find this project interesting, consider giving the repository a star!