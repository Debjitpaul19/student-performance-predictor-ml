# 🎓 Student Performance Predictor

A Machine Learning project that predicts students' final mathematics grades using academic, social, and personal information.

## 🚀 Project Overview

This project uses Linear Regression to predict students' final grades (G3) using the UCI Student Performance Dataset.

Two predictive models have been developed:

- **Model 1:** Predicts final grades without previous examination grades.
- **Model 2:** Predicts final grades using previous examination grades (G1 and G2).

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