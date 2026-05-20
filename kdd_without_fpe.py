# ==========================================
# KDD WITHOUT FPE 
# ==========================================

import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score

# OUTPUT FOLDER
output_folder = "C:/Users/Anshu Nurbash/OneDrive/Desktop/capstone/output_kdd_without_fpe"
os.makedirs(output_folder, exist_ok=True)

# ==========================================
# 1. LOAD DATASET
# ==========================================
print("\n--- STEP 1: LOADING DATASET ---")

data = pd.read_csv("C:/Users/Anshu Nurbash/OneDrive/Desktop/capstone/datasets/kdd_preprocessed.csv")
print("Shape:", data.shape)

# ==========================================
# 2. SPLIT FEATURES (WEAK BASELINE)
# ==========================================

print("\n--- STEP 2: SPLITTING DATA ---")

data.columns = data.columns.str.strip()

# Use ONLY 10 features 
X = data.iloc[:, :10]
y = data.iloc[:, -1]

print("Using ONLY 10 features:", X.shape)
# ==========================================
# 3. TRAIN TEST SPLIT
# ==========================================
print("\n--- STEP 3: TRAIN TEST SPLIT ---")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train:", X_train.shape)
print("Test:", X_test.shape)

# Save train dataset
pd.DataFrame(X_train)\
  .assign(Label=y_train)\
  .to_csv(output_folder + "/train_data_kdd.csv", index=False)

# Save test dataset
pd.DataFrame(X_test)\
  .assign(Label=y_test)\
  .to_csv(output_folder + "/test_data_kdd.csv", index=False)

# ==========================================
# 4. MODEL (WEAKER MODEL)
# ==========================================
print("\n--- STEP 4: MODEL TRAINING ---")

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ==========================================
# 5. EVALUATION
# ==========================================
print("\n--- STEP 5: EVALUATION ---")

y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
acc = accuracy_score(y_test, y_pred)

TN, FP, FN, TP = cm.ravel()

precision = TP / (TP + FP)
recall = TP / (TP + FN)

print("Accuracy:", acc)
print("Precision:", precision)
print("Recall:", recall)

# Save results
pd.DataFrame({
    "TP":[TP], "TN":[TN], "FP":[FP], "FN":[FN],
    "Accuracy":[acc],
    "Precision":[precision],
    "Recall":[recall]
}).to_csv(output_folder + "/results_kdd_without_fpe.csv", index=False)
