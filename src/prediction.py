import joblib
import pandas as pd

# Load trained model
model = joblib.load('models/student_model.pkl')

try:
    # Get user input
    study_hours = float(input("Enter study hours: "))
    attendance = float(input("Enter attendance percentage: "))
    previous_score = float(input("Enter previous score: "))
    sleep_hours = float(input("Enter sleep hours: "))

    # Input validation
    if not 0 <= study_hours <= 24:
        print("Invalid study hours! Enter between 0 and 24.")

    elif not 0 <= attendance <= 100:
        print("Invalid attendance! Enter between 0 and 100.")

    elif not 0 <= previous_score <= 100:
        print("Invalid previous score! Enter between 0 and 100.")

    elif not 0 <= sleep_hours <= 24:
        print("Invalid sleep hours! Enter between 0 and 24.")

    else:
        new_data = pd.DataFrame({
            'StudyHours': [study_hours],
            'Attendance': [attendance],
            'PreviousScore': [previous_score],
            'SleepHours': [sleep_hours]
        })

        prediction = model.predict(new_data)

        predicted_score = max(0, min(100, prediction[0]))

        print("\nPredicted Student Score:", round(predicted_score, 2))

except ValueError:
    print("Invalid input! Please enter numeric values only.")