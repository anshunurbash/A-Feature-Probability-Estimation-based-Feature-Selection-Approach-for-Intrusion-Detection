# A Feature Probability Estimation-Based Feature Selection Approach for Intrusion Detection

## 📌 Overview

This project focuses on improving the performance of Intrusion Detection Systems (IDS) using feature reduction techniques inspired by **Feature Probability Estimation (FPE)**.

Modern IDS datasets contain a large number of redundant and irrelevant features, which increase:

* Computational complexity
* Training time
* Memory usage
* False alarm rates

To address this problem, this project performs:

* Data preprocessing
* Feature selection
* Machine learning-based intrusion detection
* Performance evaluation

The system was tested on:

* **CICIDS2017 Dataset**
* **KDD Cup 99 Dataset**

# 🎯 Objectives

* Reduce unnecessary features from IDS datasets
* Improve intrusion detection accuracy
* Reduce model training complexity
* Compare performance of multiple ML models
* Evaluate effectiveness of feature reduction

# 🛠 Technologies Used

| Technology          | Purpose               |
| ------------------- | --------------------- |
| Python              | Programming Language  |
| Pandas              | Data Processing       |
| NumPy               | Numerical Computation |
| Scikit-learn        | Machine Learning      |
| Random Forest       | Classification        |
| SVM                 | Classification        |
| Logistic Regression | Classification        |

# 📂 Datasets Used

## 1️⃣ CICIDS2017

A modern intrusion detection dataset developed by the Canadian Institute for Cybersecurity.

### Contains:

* Benign traffic
* DDoS attacks
* PortScan attacks
* Brute Force attacks
* Web attacks

### Features:

* Around 78–84 features
* Millions of network traffic records

## 2️⃣ KDD Cup 99

A benchmark IDS dataset commonly used for intrusion detection research.

### Attack Categories:

* DoS
* Probe
* R2L
* U2R

### Features:

* 41 features
* Around 4.9 million records

# ⚙️ Project Workflow

## Step 1: Dataset Loading

The dataset is loaded using Pandas.

## Step 2: Data Preprocessing

* Remove invalid values
* Remove missing values
* Convert labels into binary format
* Keep only numeric features

## Step 3: Normalization

Min-Max Scaling is used to scale feature values between 0 and 1.

## Step 4: Feature Reduction

Feature selection is performed using:

* Chi-Square (SelectKBest)

Top 50% important features are selected.

## Step 5: Model Training

Machine learning models used:

* Random Forest
* Support Vector Machine (SVM)
* Logistic Regression

## Step 6: Evaluation

Performance metrics:

* Accuracy
* Precision
* Recall
* Confusion Matrix

# 🧠 Feature Reduction

Feature reduction helps:

* Remove redundant features
* Improve model accuracy
* Reduce training time
* Reduce overfitting
* Improve IDS efficiency

Example:

* Original Features → 78
* Reduced Features → 39

# 📊 Confusion Matrix

The confusion matrix is used to evaluate classification performance.

| Actual / Predicted | Attack              | Normal              |
| ------------------ | ------------------- | ------------------- |
| Attack             | True Positive (TP)  | False Negative (FN) |
| Normal             | False Positive (FP) | True Negative (TN)  |

### Metrics:

* Accuracy
* Precision
* Recall

# 📈 Results

The experimental results show that:

* Feature reduction improves model performance
* Random Forest achieved the best performance
* Accuracy improved even after reducing features by 50%
* Reduced computational complexity


# 🚀 How to Run the Project

## 1️⃣ Install Dependencies

```bash
pip install pandas numpy scikit-learn
```

## 2️⃣ Run CICIDS Pipeline

```bash
python cicids_pipeline.py
```

## 3️⃣ Run KDD Pipeline

```bash
python kdd_pipeline.py
```

# 📁 Output Files

The project generates:

* normalized_data.csv
* selected_features.csv
* model_comparison.csv
* train_data.csv
* test_data.csv
* results.csv


# 🔍 Machine Learning Models Used

## Random Forest

* Ensemble learning method
* Best performing model
* Handles high-dimensional data efficiently

## SVM

* Effective for classification tasks
* Uses hyperplanes for separation

## Logistic Regression

* Binary classification algorithm
* Simple and efficient

# 📚 Future Scope

* Implement complete FPE probability equations
* Apply deep learning techniques
* Real-time intrusion detection
* Deploy IDS in cloud environments
* Improve attack classification accuracy


# 🏆 Conclusion

This project demonstrates that intelligent feature reduction significantly improves intrusion detection systems.

By removing irrelevant features:

* Accuracy improved
* Complexity reduced
* Training became faster
* False alarms decreased

The project validates that feature selection is an effective approach for building efficient IDS systems.


# 👨‍💻 Authors

* Anshu Nurbash

# 📖 Reference

Based on research work:

**“A Feature Probability Estimation-based Feature Selection Approach for Intrusion Detection”**
IEEE RAIT 2025
