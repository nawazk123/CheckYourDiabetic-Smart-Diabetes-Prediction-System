import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

# Create model folder if not exists
os.makedirs("model", exist_ok=True)

# Load Dataset
url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
data = pd.read_csv(url)

# Select Features
X = data[['Glucose', 'BloodPressure', 'BMI', 'Age', 'Insulin']]
y = data['Outcome']

# Handle Missing or Zero Values
X = X.replace(0, X.median())

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training
model = LogisticRegression(max_iter=300)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f" Model trained successfully | Accuracy: {acc * 100:.2f}%")

# Save Model
joblib.dump(model, "model/diabetes_model.pkl")
print(" Model saved at model/diabetes_model.pkl")
