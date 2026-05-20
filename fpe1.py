import os
import pandas as pd
import numpy as np
import numbers
import warnings
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")


# 1. CREATE REQUIRED FOLDERS
os.makedirs("datasets", exist_ok=True)
os.makedirs("output", exist_ok=True)

# 2. LOAD RAW KDD DATASET
print("Loading KDD dataset...")
data = pd.read_csv("kdd_preprocessed.csv", header=None)
print("Dataset shape:", data.shape)

# 3. PREPROCESSING STEP
# KDD has categorical features (protocol, service, flag)
# We encode them so FPE can work properly
categorical_cols = data.select_dtypes(include=["object"]).columns
label_encoders = {}
for col in categorical_cols:
    data[col] = data[col].astype(str)   
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le


print("Categorical features encoded")

# Convert labels to binary (normal = 0, attack = 1)
label_col = data.columns[-1]
data[label_col] = data[label_col].apply(lambda x: 0 if x == 0 else 1)

print("Labels converted to binary")

# Save preprocessed dataset 
data.to_csv("datasets/kdd_preprocessed.csv", index=False, header=False)
print("Preprocessed dataset saved as datasets/kdd_preprocessed.csv")

# 4. FEATURE PROBABILITY ESTIMATION (FPE)
def fpefs(data):
    df = pd.DataFrame(data)
    col = len(df.columns)
    nfeatures = col - 1
    del df  # free memory

    X = data.iloc[:, :nfeatures].copy()
    y = data.iloc[:, -1]

    # Normalize numeric features
    for f in range(nfeatures):
        K = X.iloc[:, f]
        da = K.iloc[0]
        if isinstance(da, numbers.Number) and (K.max() - K.min()) > 0:
            K = round((K - K.min()) / (K.max() - K.min()), 2)
            X.iloc[:, f] = K.astype(float)

    
    def unique(lst):
        u = []
        for x in lst:
            if x not in u:
                u.append(x)
        return u

    labels = unique(y)
    num_labels = len(labels)

    Prob = []

    for j in range(nfeatures):
        mu = 0
        ncount = 0
        Pvalue = 0

        dp = pd.Series(X.iloc[:, j])
        md = dp.groupby(dp).apply(lambda px: px.index.tolist()).to_dict()
        ulist = md.keys()
        sizeulist = len(ulist)

        for m in ulist:
            mlist = []
            for idx in md[m]:
                if y[idx] not in mlist:
                    mlist.append(y[idx])
                if len(mlist) == num_labels:
                    break

            nc = len(mlist)
            if nc < num_labels:
                mu += float(nc) / num_labels
                ncount += 1

        if ncount == 0:
            Pvalue = 0
        else:
            Pvalue = round(
                1 - 0.5 * ((sizeulist - ncount) / sizeulist + mu / ncount), 2
            )

        Prob.append(Pvalue)
        print(j, mu, ncount, sizeulist, Pvalue)

    Prob = pd.Series(Prob)
    feature_index = pd.Series(range(nfeatures))
    estimatedProbability = pd.concat([feature_index, Prob], axis=1)
    estimatedProbability.columns = ["Feature_Index", "FPE_Probability"]

    return estimatedProbability


# 5. RUN FPE
print("\nRunning Feature Probability Estimation...")
P = fpefs(data)


# 6. VERIFICATION
print("\nVerification:")
print("Number of features processed:", len(P))
print("\nTop 5 features:")
print(P.head())
print("\nBottom 5 features:")
print(P.tail())


# 7. SAVE FINAL OUTPUT
P.to_csv("output/fpe_output.csv", index=False)
print("\nFPE completed successfully.")
print("Output saved to output/fpe_output.csv")
