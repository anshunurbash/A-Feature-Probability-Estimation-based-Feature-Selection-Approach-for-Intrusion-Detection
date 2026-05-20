# ==========================================
# CICIDS CLEAN PIPELINE 
# ==========================================

import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score

# ==========================================
# OUTPUT FOLDER
# ==========================================
output_folder = "C:/Users/Anshu Nurbash/OneDrive/Desktop/capstone/output"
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

# Keep numeric
X = X.select_dtypes(include=[np.number])

# Clean
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X = X.dropna()
y = y.loc[X.index]

print("After cleaning:", X.shape)

# Convert labels
y = y.apply(lambda x: 0 if x == 'BENIGN' else 1)

print("Labels converted to binary")

# Normalize
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

print("Normalization completed")
print("Min:", X_scaled.min(), "Max:", X_scaled.max())

# Save normalized safely
norm_path = output_folder + "/normalized_data.csv"
if os.path.exists(norm_path):
    os.remove(norm_path)

pd.DataFrame(X_scaled, columns=X.columns)\
  .assign(Label=y)\
  .to_csv(
      norm_path,
      index=False,
      float_format="%.2f"
  )

print("Normalized data saved")

# ==========================================
# 3. FPE
# ==========================================
print("\n--- STEP 3: FPE CALCULATION ---")

n = X_scaled.shape[0]
k = X_scaled.shape[1]

fpe = (n + k) / (n - k)
print("FPE Value:", fpe)

pd.DataFrame({
    "Samples":[n],
    "Features":[k],
    "FPE":[fpe]
}).to_csv(
    output_folder + "/fpe.csv",
    index=False,
    float_format="%.2f"
)

# ==========================================
# 4. FEATURE SELECTION
# ==========================================
print("\n--- STEP 4: FEATURE SELECTION ---")

k_select = int(k * 0.5)

selector = SelectKBest(score_func=chi2, k=k_select)
X_selected = selector.fit_transform(X_scaled, y)

print("Total Features:", k)
print("Selected Features:", k_select)

selected_features = X.columns[selector.get_support()]

print("\nSelected Features:")
for f in selected_features:
    print(f)

pd.DataFrame(X_selected, columns=selected_features)\
  .assign(Label=y)\
  .to_csv(
      output_folder + "/selected_features.csv",
      index=False,
      float_format="%.3f"
  )

# ==========================================
# 5. TRAIN MODELS
# ==========================================
print("\n--- STEP 5: TRAINING MODELS ---")

X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y, test_size=0.2, random_state=42
)

print("Training set:", X_train.shape)
print("Testing set:", X_test.shape)

models = {
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "Logistic Regression": LogisticRegression(max_iter=1000)
}

results = []

for name, model in models.items():
    print(f"\n--- {name} ---")
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print("Accuracy:", acc)
    
    results.append([name, acc])

pd.DataFrame(results, columns=["Model","Accuracy"])\
  .to_csv(
      output_folder + "/model_comparison.csv",
      index=False,
      float_format="%.2f"
  )

# Save train dataset
train_df = pd.DataFrame(X_train, columns=selected_features)
train_df['Label'] = y_train.values
train_df.to_csv(
    output_folder + "/train_data.csv",
    index=False,
    float_format="%.2f"
)

# Save test dataset
test_df = pd.DataFrame(X_test, columns=selected_features)
test_df['Label'] = y_test.values
test_df.to_csv(
    output_folder + "/test_data.csv",
    index=False,
    float_format="%.2f"
)

print("Train & Test datasets saved")

# ==========================================
# 6. FINAL EVALUATION (RF)
# ==========================================
print("\n--- STEP 6: FINAL EVALUATION ---")

rf = RandomForestClassifier()
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)

print("Confusion Matrix:\n", cm)
print("Accuracy:", accuracy)

TN, FP, FN, TP = cm.ravel()

precision = TP / (TP + FP)
recall = TP / (TP + FN)

print("\nTP:", TP)
print("TN:", TN)
print("FP:", FP)
print("FN:", FN)
print("Precision:", precision)
print("Recall:", recall)

pd.DataFrame({
    "TP":[TP],
    "TN":[TN],
    "FP":[FP],
    "FN":[FN],
    "Accuracy":[accuracy],
    "Precision":[precision],
    "Recall":[recall]
}).to_csv(
    output_folder + "/results.csv",
    index=False,
    float_format="%.2f"
)

print("\nAll files saved successfully!")
