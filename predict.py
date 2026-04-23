"""
predict.py — Load saved model and evaluate any new student.
Run: python predict.py
"""

import numpy as np
import joblib

model  = joblib.load('model.joblib')
scaler = joblib.load('scaler.joblib')


def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    """
    Predict Pass/Fail for a new student using the trained ANN.
    
    Returns dict: {result: 0|1, label: 'Fail'|'Pass', confidence: float}
    """
    X_new        = np.array([[attendance, assignment, quiz, mid, study_hours]])
    X_scaled     = scaler.transform(X_new)
    prediction   = model.predict(X_scaled)[0]
    proba        = model.predict_proba(X_scaled)[0]
    confidence   = round(proba[prediction] * 100, 1)
    label        = "Pass" if prediction == 1 else "Fail"
    return {"result": int(prediction), "label": label, "confidence": confidence}


if __name__ == "__main__":
    print("\n🎓 Student Performance Evaluator (CLI)\n")
    print("Enter student details (press Enter for each):")
    
    try:
        attendance  = float(input("  Attendance    (0-100): "))
        assignment  = float(input("  Assignment marks     : "))
        quiz        = float(input("  Quiz marks           : "))
        mid         = float(input("  Mid-term marks       : "))
        study_hours = float(input("  Daily study hours    : "))
    except ValueError:
        print("❌ Please enter numeric values.")
        exit(1)

    result = evaluate_student(attendance, assignment, quiz, mid, study_hours)
    symbol = "✅" if result['label'] == "Pass" else "❌"
    print(f"\n{symbol} Predicted Result : {result['label']}")
    print(f"   Confidence       : {result['confidence']}%")
