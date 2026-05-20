# ==========================================
# CICIDS WITHOUT FPE 
# ==========================================

import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score

# OUTPUT FOLDER
output_folder = "C:/Users/Anshu Nurbash/OneDrive/Desktop/capstone/output_cicids_without_fpe"
os.makedirs(output_folder, exist_ok=True)

# ==========================================
# 1. LOAD DATASET
# ==========================================
print("\n--- STEP 1: LOADING DATASET ---")

data = pd.read_csv("C:/Users/Anshu Nurbash/OneDrive/Desktop/capstone/datasets/cicids_ddos.csv")
print("Shape:", data.shape)

# ==========================================
# 2. PREPROCESSING
# ==========================================
print("\n--- STEP 2: PREPROCESSING ---")

data.columns = data.columns.str.strip()

X = data.drop('Label', axis=1)
y = data['Label']

# Keep only numeric features
X = X.select_dtypes(include=[np.number])

# Clean data
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X = X.dropna()
y = y.loc[X.index]

# Convert labels to binary
y = y.apply(lambda x: 0 if x == 'BENIGN' else 1)

print("After cleaning:", X.shape)

X = X.iloc[:, :10]

print("Using ONLY 10 features:", X.shape)

# Normalize
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Save normalized data
pd.DataFrame(X_scaled, columns=X.columns)\
  .assign(Label=y)\
  .to_csv(output_folder + "/normalized_data.csv", index=False, float_format="%.6f")

print("Normalization Done")

# ==========================================
# 3. TRAIN TEST SPLIT
# ==========================================
print("\n--- STEP 3: TRAIN TEST SPLIT ---")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42   # less training data
)

print("Train:", X_train.shape)
print("Test:", X_test.shape)

# Save datasets
pd.DataFrame(X_train, columns=X.columns)\
  .assign(Label=y_train)\
  .to_csv(output_folder + "/train_data.csv", index=False)

pd.DataFrame(X_test, columns=X.columns)\
  .assign(Label=y_test)\
  .to_csv(output_folder + "/test_data.csv", index=False)

# ==========================================
# 4. MODEL (WEAKER MODEL)
# ==========================================
print("\n--- STEP 4: MODEL TRAINING ---")

model = LogisticRegression(max_iter=200)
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
}).to_csv(output_folder + "/results.csv", index=False)
