import pandas as pd

data = {
    'StudyHours': [2, 3, 4, 5, 6, 7, 8, 1, 4, 6, 3, 8, 5, 7, 2, 9, 4, 6, 3, 5],
    'Attendance': [60, 65, 70, 75, 80, 85, 90, 50, 72, 88, 67, 95, 78, 82, 55, 98, 74, 86, 63, 77],
    'PreviousScore': [45, 50, 55, 60, 65, 70, 80, 35, 58, 75, 52, 85, 62, 72, 40, 90, 59, 78, 48, 63],
    'SleepHours': [5, 6, 6, 7, 7, 8, 8, 4, 6, 7, 5, 8, 6, 7, 5, 8, 6, 7, 5, 7],
    'Scores': [40, 45, 50, 60, 65, 75, 85, 30, 58, 78, 48, 90, 63, 74, 38, 95, 60, 80, 46, 68]
}

df = pd.DataFrame(data)
import os

os.makedirs('data', exist_ok=True)
df.to_csv('data/student_data.csv', index=False)

print("Dataset saved successfully!")

print(df.head())
print(df.shape)
print("\n--- Dataset Information ---")
print(df.info())

print("\n--- Statistical Summary ---")
print(df.describe())

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Correlation ---")
print(df.corr())
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

plt.scatter(df['StudyHours'], df['Scores'])

plt.xlabel('Study Hours')
plt.ylabel('Student Scores')
plt.title('Study Hours vs Student Scores')

plt.show()
features = ['StudyHours', 'Attendance', 'PreviousScore', 'SleepHours']

for feature in features:
    plt.figure(figsize=(6, 4))
    plt.scatter(df[feature], df['Scores'])
    plt.xlabel(feature)
    plt.ylabel('Scores')
    plt.title(f'{feature} vs Scores')
    plt.show()
    X = df[['StudyHours', 'Attendance', 'PreviousScore', 'SleepHours']]
y = df['Scores']

print("Features:")
print(X.head())

print("\nTarget:")
print(y.head())
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data size:", X_train.shape)
print("Testing data size:", X_test.shape)
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)

print("Model training completed!")
y_pred = model.predict(X_test)

print("Actual Scores:")
print(list(y_test))

print("\nPredicted Scores:")
print(y_pred)
comparison = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})

print(comparison)
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)
from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("Random Forest Predictions:", rf_pred)

print("Random Forest MAE:",
      mean_absolute_error(y_test, rf_pred))

print("Random Forest MSE:",
      mean_squared_error(y_test, rf_pred))

print("Random Forest R2:",
      r2_score(y_test, rf_pred))
results = pd.DataFrame({
    'Model': ['Linear Regression', 'Random Forest'],
    'MAE': [
        mean_absolute_error(y_test, y_pred),
        mean_absolute_error(y_test, rf_pred)
    ],
    'MSE': [
        mean_squared_error(y_test, y_pred),
        mean_squared_error(y_test, rf_pred)
    ],
    'R2 Score': [
        r2_score(y_test, y_pred),
        r2_score(y_test, rf_pred)
    ]
})

print("\n--- Model Comparison ---")
print(results)
import joblib
from sklearn.linear_model import LinearRegression

final_model = LinearRegression()

final_model.fit(X, y)

joblib.dump(final_model, 'models/student_model.pkl')

print("Final model saved successfully!")