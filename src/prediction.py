import joblib
import pandas as pd

model = joblib.load('models/student_model.pkl')

new_data = pd.DataFrame({
    'StudyHours': [9],
    'Attendance': [95],
    'PreviousScore': [85],
    'SleepHours': [8]
})

prediction = model.predict(new_data)

print("Predicted Student Score:", prediction[0])