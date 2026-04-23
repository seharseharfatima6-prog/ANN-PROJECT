"""
ANN-Based Student Performance Evaluator
Tasks 1, 3, 4, 5, 6, 7, 8 — Train and save the model
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# TASK 1 – Understand the Dataset
# ─────────────────────────────────────────────
print("=" * 55)
print("  TASK 1 — Understanding the Dataset")
print("=" * 55)

df = pd.read_excel("dataset.xlsx")

print("\n📌 First 5 rows:")
print(df.head().to_string())

print("\n📌 Column names:", df.columns.tolist())
print("📌 Dataset shape:", df.shape)

print("""
📌 Column descriptions:
  attendance   — % of classes the student attended
  assignment   — marks scored in assignments
  quiz         — marks scored in quizzes
  mid          — marks scored in mid-term exam
  study_hours  — daily study hours outside class
  result       — 0 = Fail, 1 = Pass  ← TARGET VARIABLE

📌 Problem type: CLASSIFICATION
   The output 'result' is a binary label (0 or 1),
   so we predict which class a student belongs to —
   this is classification, NOT regression.
""")

# ─────────────────────────────────────────────
# TASK 3 – Data Preprocessing
# ─────────────────────────────────────────────
print("=" * 55)
print("  TASK 3 — Data Preprocessing")
print("=" * 55)

X = df[['attendance', 'assignment', 'quiz', 'mid', 'study_hours']]
y = df['result']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\n✅ Training samples : {X_train.shape[0]}")
print(f"✅ Testing  samples : {X_test.shape[0]}")
print("""
📌 Why scaling is required for ANN:
   ANNs use gradient descent. Features on different
   scales (attendance 0-100 vs study_hours 0-20) cause
   larger-valued features to dominate weight updates,
   leading to slow/unstable training. StandardScaler
   transforms each feature to mean=0, std=1 so all
   features contribute equally.
""")

# ─────────────────────────────────────────────
# TASK 4 – Build ANN Model
# ─────────────────────────────────────────────
print("=" * 55)
print("  TASK 4 — Build ANN Model")
print("=" * 55)

model = MLPClassifier(
    hidden_layer_sizes=(64, 32),   # 2 hidden layers: 64 and 32 neurons
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    verbose=False,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=15
)

print("""
📌 ANN Architecture:
   Input  layer  → 5 neurons  (one per feature)
   Hidden layer 1→ 64 neurons (ReLU activation)
   Hidden layer 2→ 32 neurons (ReLU activation)
   Output layer  → 1 neuron   (sigmoid → 0 or 1)

📌 Key concepts:
   Neurons          — mathematical units that compute a
                      weighted sum + apply activation fn.
   Activation fns   — ReLU(x)=max(0,x) adds non-linearity
                      so the network can learn complex patterns.
   Hidden layers    — intermediate layers between input and
                      output; more layers = richer patterns.
""")

# ─────────────────────────────────────────────
# TASK 5 – Train the Model
# ─────────────────────────────────────────────
print("=" * 55)
print("  TASK 5 — Training the Model")
print("=" * 55)

model.fit(X_train_scaled, y_train)

print(f"\n✅ Training complete!")
print(f"   Iterations run   : {model.n_iter_}")
best = f"{model.best_loss_:.4f}" if model.best_loss_ is not None else "N/A"
print(f"   Best val loss    : {best}")
print(f"   Converged        : {model.n_iter_ < model.max_iter}")

# ─────────────────────────────────────────────
# TASK 6 – Evaluate Model
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("  TASK 6 — Model Evaluation")
print("=" * 55)

y_pred = model.predict(X_test_scaled)
acc    = accuracy_score(y_test, y_pred)
cm     = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=['Fail', 'Pass'])

print(f"\n✅ Accuracy : {acc*100:.2f}%")
print("\n📌 Confusion Matrix:")
print(cm)
print("\n📌 Classification Report:")
print(report)

print(f"""
📌 Interpretation:
   Accuracy = fraction of correct predictions = {acc*100:.1f}%
   
   Confusion Matrix layout:
         Predicted Fail  Predicted Pass
   Actual Fail  [{cm[0,0]:>4}]         [{cm[0,1]:>4}]    ← False Positives
   Actual Pass  [{cm[1,0]:>4}]         [{cm[1,1]:>4}]    ← False Negatives
   
   False Positives ({cm[0,1]}) — model predicted Pass but student actually Failed.
   False Negatives ({cm[1,0]}) — model predicted Fail but student actually Passed.
""")

# Plot confusion matrix heatmap (Bonus)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Fail', 'Pass'],
            yticklabels=['Fail', 'Pass'], ax=ax)
ax.set_title('Confusion Matrix — ANN Student Evaluator', fontsize=13, pad=12)
ax.set_xlabel('Predicted Label', fontsize=11)
ax.set_ylabel('True Label', fontsize=11)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
print("✅ confusion_matrix.png saved.")

# Loss curve
fig2, ax2 = plt.subplots(figsize=(7, 4))
ax2.plot(model.loss_curve_, label='Training Loss', color='steelblue')
if hasattr(model, 'validation_scores_') and model.validation_scores_:
    ax2_r = ax2.twinx()
    ax2_r.plot(model.validation_scores_, label='Val Accuracy',
               color='orange', linestyle='--')
    ax2_r.set_ylabel('Validation Accuracy', color='orange')
ax2.set_title('Training Loss Curve', fontsize=13)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss', color='steelblue')
ax2.legend(loc='upper right')
plt.tight_layout()
plt.savefig('loss_curve.png', dpi=150)
print("✅ loss_curve.png saved.")

# ─────────────────────────────────────────────
# TASK 7 – Evaluation Function
# ─────────────────────────────────────────────
def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    """
    Predict whether a new student will Pass (1) or Fail (0).
    
    Parameters:
        attendance   (int/float): attendance percentage 0-100
        assignment   (int/float): assignment marks
        quiz         (int/float): quiz marks
        mid          (int/float): mid-term marks
        study_hours  (int/float): daily study hours
    
    Returns:
        dict with 'result' (0/1), 'label' ('Fail'/'Pass'), 'confidence' (%)
    """
    X_new = np.array([[attendance, assignment, quiz, mid, study_hours]])
    X_new_scaled = scaler.transform(X_new)
    prediction   = model.predict(X_new_scaled)[0]
    proba        = model.predict_proba(X_new_scaled)[0]
    confidence   = proba[prediction] * 100
    label        = "Pass" if prediction == 1 else "Fail"
    return {"result": int(prediction), "label": label, "confidence": round(confidence, 1)}

# Quick test
print("\n📌 TASK 7 — evaluate_student() test:")
sample = evaluate_student(85, 90, 80, 70, 6)
print(f"   Attendance=85, Assignment=90, Quiz=80, Mid=70, Hours=6 → {sample}")
sample2 = evaluate_student(40, 30, 25, 20, 1)
print(f"   Attendance=40, Assignment=30, Quiz=25, Mid=20, Hours=1 → {sample2}")

# ─────────────────────────────────────────────
# TASK 8 – Save Model & Scaler
# ─────────────────────────────────────────────
joblib.dump(model,  'model.joblib')
joblib.dump(scaler, 'scaler.joblib')

print("""
✅ TASK 8 — Model saved to model.joblib
✅           Scaler saved to scaler.joblib

📌 Why save BOTH?
   The scaler transforms raw input to the same scale the
   model was trained on. Saving only the model means new
   inputs won't be scaled → wrong/garbage predictions.
   Both files together recreate the exact prediction pipeline.
""")

print("=" * 55)
print("  Training pipeline complete ✅")
print("=" * 55)
