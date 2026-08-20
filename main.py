import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


data = pd.read_csv("student_data.csv")

print("First 5 rows of dataset:")
print(data.head())


print("\nDataset information:")
print(data.info())

print("\nMissing values:")
print(data.isnull().sum())


X = data[["study_hours", "attendance", "previous_marks", "assignment_score"]]
y = data["result"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))


model = LogisticRegression()


model.fit(X_train, y_train)


y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(report)


print("\nEnter new student details for prediction:")

study_hours = float(input("Study hours: "))
attendance = float(input("Attendance: "))
previous_marks = float(input("Previous marks: "))
assignment_score = float(input("Assignment score: "))


new_student = pd.DataFrame(
    [[study_hours, attendance, previous_marks, assignment_score]],
    columns=["study_hours", "attendance", "previous_marks", "assignment_score"]
)


prediction = model.predict(new_student)
probability = model.predict_proba(new_student)

if prediction[0] == 1:
    print("\nPrediction: PASS")
else:
    print("\nPrediction: FAIL")

print(f"Probability of Fail: {probability[0][0] * 100:.2f}%")
print(f"Probability of Pass: {probability[0][1] * 100:.2f}%")


fail_prob = probability[0][0] * 100
pass_prob = probability[0][1] * 100

labels1 = ["Fail", "Pass"]
values1 = [fail_prob, pass_prob]

plt.figure(figsize=(6, 4))
plt.bar(labels1, values1)

for i, v in enumerate(values1):
    plt.text(i, v + 1, f"{v:.2f}%", ha='center')

plt.title("Single Student Prediction Probability")
plt.xlabel("Result")
plt.ylabel("Probability (%)")
plt.ylim(0, 110)
plt.show()


pass_count = data[data["result"] == 1].shape[0]
fail_count = data[data["result"] == 0].shape[0]

labels2 = ["Pass", "Fail"]
values2 = [pass_count, fail_count]

plt.figure(figsize=(6, 4))
plt.bar(labels2, values2)

for i, v in enumerate(values2):
    plt.text(i, v + 0.5, str(v), ha='center')

plt.title("Total Number of Students: Pass vs Fail")
plt.xlabel("Result")
plt.ylabel("Number of Students")
plt.show()