import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


# 1. Load KDD Dataset
data = pd.read_csv("datasets/kdd.csv", header=None)

print("Dataset shape:", data.shape)

# 2. Separate features and label

X = data.iloc[:, :-1]   # first 41 columns
y = data.iloc[:, -1]    # last column (label)


# 3. Encode categorical features
# protocol_type, service, flag
categorical_cols = [1, 2, 3]

le = LabelEncoder()
for col in categorical_cols:
    X[col] = le.fit_transform(X[col])

print("Categorical features encoded")


# 4. Convert labels to binary
# normal = 0, attack = 1

y = y.apply(lambda x: 0 if x == 'normal.' else 1)

print("Labels converted to binary")


# 5. Normalize numeric features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)


# 6. Combine features and label

preprocessed_data = pd.DataFrame(X_scaled)
preprocessed_data['label'] = y.values


# 7. Save preprocessed data
preprocessed_data.to_csv("datasets/kdd_preprocessed.csv", index=False)

print("Preprocessing completed successfully!")
print("Saved as datasets/kdd_preprocessed.csv")
