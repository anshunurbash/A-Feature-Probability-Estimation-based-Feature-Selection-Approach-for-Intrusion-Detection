
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

print("Loading datasets...")

#Load preprocessed KDD dataset
data = pd.read_csv("kdd_preprocessed.csv")

#Separate features and label
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

print("Dataset shape:", X.shape)

#Load FPE output
fpe = pd.read_csv("output/fpe_output.csv")

#Sort features by FPE probability (descending)
fpe_sorted = fpe.sort_values(by="FPE_Probability", ascending=False)

#Select top 50% features
num_features = int(0.5 * len(fpe_sorted))
top_features = fpe_sorted.head(num_features)["Feature_Index"].values

print("Total features:", len(fpe_sorted))
print("Selected top 50% features:", num_features)

#Create reduced feature set
X_reduced = X.iloc[:, top_features]

print("Reduced dataset shape:", X_reduced.shape)

#Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_reduced, y, test_size=0.3, random_state=42
)

#Train ML Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100)
}

print("\nTraining and Testing Models...\n")

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.4f}")

print("\nML Training & Testing completed successfully.")
