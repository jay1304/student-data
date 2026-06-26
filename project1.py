import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load Dataset
df = pd.read_csv("student_data.csv")

# Input Features
X = df[['StudyHours', 'Attendance']]

# Target Variable
y = df['Marks']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Accuracy Check
mae = mean_absolute_error(y_test, predictions)

print("Actual Marks:")
print(y_test.values)

print("\nPredicted Marks:")
print(predictions)

print("\nMean Absolute Error:")
print(round(mae, 2))

# New Student Prediction
# Predict for New Student
study_hours = 7
attendance = 85

new_data = pd.DataFrame({
    'StudyHours': [study_hours],
    'Attendance': [attendance]
})

new_prediction = model.predict(new_data)

print(
    f"\nPredicted Marks for {study_hours} study hours and {attendance}% attendance:"
)
print(round(new_prediction[0], 2))