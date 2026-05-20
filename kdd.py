import pandas as pd
import numpy as np
import os

from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score

# OUTPUT FOLDER
output_folder = "C:/Users/Anshu Nurbash/OneDrive/Desktop/capstone/output_kdd"
os.makedirs(output_folder, exist_ok=True)

# ==========================================
# 1. LOAD DATASET
# ==========================================
print("\n--- STEP 1: LOADING DATASET ---")

data = pd.read_csv("C:/Users/Anshu Nurbash/OneDrive/Desktop/capstone/datasets/kdd_preprocessed.csv")

print("Shape:", data.shape)

# ==========================================
# 2. SPLIT FEATURES
# ==========================================
print("\n--- STEP 2: SPLITTING DATA ---")

# Remove spaces from column names
data.columns = data.columns.str.strip()

# Use last column as label (safe method)
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

print("Features shape:", X.shape)
print("Label shape:", y.shape)

# ==========================================
# 3. FPE
# ==========================================
print("\n--- STEP 3: FPE CALCULATION ---")

n = X.shape[0]
k = X.shape[1]

fpe = (n + k) / (n - k)
print("FPE Value:", fpe)

pd.DataFrame({
    "Samples":[n],
    "Features":[k],
    "FPE":[fpe]
}).to_csv(output_folder + "/fpe_kdd.csv", index=False)

# ==========================================
# 4. FEATURE SELECTION (50%)
# ==========================================
print("\n--- STEP 4: FEATURE SELECTION ---")

k_select = int(k * 0.5)

selector = SelectKBest(score_func=chi2, k=k_select)
X_selected = selector.fit_transform(X, y)

print("Total Features:", k)
print("Selected Features:", k_select)

selected_features = X.columns[selector.get_support()]

print("\nSelected Features:")
for f in selected_features:
    print(f)

pd.DataFrame(X_selected, columns=selected_features)\
  .assign(Label=y)\
  .to_csv(output_folder + "/selected_features_kdd.csv", index=False)

# ==========================================
# 5. TRAIN MODELS
# ==========================================
print("\n--- STEP 5: TRAINING MODELS ---")

X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y, test_size=0.2, random_state=42
)

models = {
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "Logistic Regression": LogisticRegression(max_iter=1000)
}

for name, model in models.items():
    print(f"\n--- {name} ---")
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print("Accuracy:", acc)

# Save train dataset
train_df = pd.DataFrame(X_train, columns=selected_features)
train_df['Label'] = y_train.values
train_df.to_csv(
    output_folder + "/train_data_kdd.csv",
    index=False,
    float_format="%.6f"
)

# Save test dataset
test_df = pd.DataFrame(X_test, columns=selected_features)
test_df['Label'] = y_test.values
test_df.to_csv(
    output_folder + "/test_data_kdd.csv",
    index=False,
    float_format="%.6f"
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
}).to_csv(output_folder + "/results_kdd.csv", index=False)
