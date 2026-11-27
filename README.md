# 🎓 Student Performance Prediction using Machine Learning

## 📌 Project Overview

Student Performance Prediction is a Machine Learning project that predicts students' exam scores based on different academic and lifestyle factors.

The project uses multiple features, including study hours, attendance, previous exam scores, and sleep hours, to predict student performance.

Two Machine Learning algorithms, Linear Regression and Random Forest Regression, are implemented and compared to identify the better-performing model.

## 🎯 Objectives

- Analyze student performance data.
- Explore relationships between different features.
- Build predictive models using Machine Learning.
- Evaluate model performance using standard metrics.
- Compare multiple regression algorithms.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

## 📊 Dataset Description

The dataset contains 20 student records and 5 columns.

| Feature | Description |
|---|---|
| StudyHours | Number of hours spent studying |
| Attendance | Student attendance percentage |
| PreviousScore | Score obtained in the previous examination |
| SleepHours | Number of hours slept per day |
| Scores | Final examination score (Target Variable) |

## ⚙️ Project Workflow

1. Data Collection
2. Exploratory Data Analysis (EDA)
3. Data Visualization
4. Feature and Target Selection
5. Train-Test Split
6. Linear Regression Model Training
7. Random Forest Model Training
8. Model Prediction
9. Model Evaluation
10. Model Comparison

## 🤖 Machine Learning Algorithms

### 1. Linear Regression
Used to predict student scores by identifying relationships between input features and the target variable.

### 2. Random Forest Regression
Uses multiple decision trees and combines their predictions to estimate student scores.

## 📈 Model Evaluation

The models were evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

### Model Comparison Results

| Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 2.51 | 3.69 |
| MSE | 9.08 | 18.61 |
| R² Score | 0.9831 | 0.9654 |

### Best Performing Model

Linear Regression performed better than Random Forest on the current test split, with a lower MAE and MSE and a higher R² score.

**Note:** The dataset contains only 20 manually created records. These results are educational and should not be interpreted as evidence of real-world predictive accuracy.

## 📂 Project Structure

Student-Performance-Prediction/
│
├── data/
│   └── student_data.csv
│
├── models/
│   └── student_model.pkl
│
├── src/
│   ├── student_prediction.py
│   └── prediction.py
│
├── requirements.txt
├── .gitignore
└── README.md
## 🚀 How to Run the Project

### Step 1: Clone the repository

```bash
git clone https://github.com/Prasanna-oss-ai/Student-Performance-Prediction.git
```

### Step 2: Navigate to the project folder

```bash
cd Student-Performance-Prediction
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the model

```bash
python student_prediction.py
```

### Step 5: Make predictions

```bash
python prediction.py
```

## 🔮 Future Improvements

- Increase dataset size using realistic student data.
- Perform cross-validation.
- Experiment with additional Machine Learning algorithms.
- Improve model generalization.
- Develop a simple web application for student score prediction.

## 👨‍💻 Author

**Prasanna Gummalla**

- GitHub: [Prasanna-oss-ai](https://github.com/Prasanna-oss-ai)
- LinkedIn: [Prasanna Gummalla](https://www.linkedin.com/in/gummalla-prasanna-285352333/)

---

⭐ If you find this project useful, feel free to explore the repository!