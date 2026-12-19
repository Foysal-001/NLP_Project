import joblib
import os

path = "models/LogisticRegression/logistic_regression.pkl"

if os.path.exists(path):
    model = joblib.load(path)

    print("Logistic Regression loaded successfully!")
    print("Model type:", type(model).__name__)
    print("Number of classes:", len(model.classes_))
else:
    print("Model file not found!")
