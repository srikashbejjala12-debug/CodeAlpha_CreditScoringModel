
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Create sample financial data
np.random.seed(42)

number_of_people = 500

income = np.random.randint(15000, 100000, number_of_people)
debt = np.random.randint(2000, 60000, number_of_people)
missed_payments = np.random.randint(0, 6, number_of_people)
employment_years = np.random.randint(0, 15, number_of_people)

# 2. Create credit labels for this demonstration dataset
credit_status = (
    (income > debt * 2) &
    (missed_payments <= 2) &
    (employment_years >= 1)
).astype(int)

# 3. Create a DataFrame
data = pd.DataFrame({
    "Income": income,
    "Debt": debt,
    "Missed_Payments": missed_payments,
    "Employment_Years": employment_years,
    "Credit_Status": credit_status
})

print("Dataset created successfully!")
print(data.head())

# 4. Separate features and target
X = data[[
    "Income",
    "Debt",
    "Missed_Payments",
    "Employment_Years"
]]

y = data["Credit_Status"]

# 5. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 6. Scale the data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 7. Train the model
model = LogisticRegression()
model.fit(X_train, y_train)

# 8. Test the model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== CREDIT SCORING MODEL ==========")
print("Model trained successfully!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 9. Predict a new applicant
new_person = pd.DataFrame({
    "Income": [60000],
    "Debt": [12000],
    "Missed_Payments": [0],
    "Employment_Years": [5]
})

new_person_scaled = scaler.transform(new_person)
result = model.predict(new_person_scaled)

print("\n========== NEW APPLICANT ==========")

if result[0] == 1:
    print("Prediction: Good Credit")
else:
    print("Prediction: Poor Credit")

print("===================================")
