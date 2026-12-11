# ============================================================
# WEEK 4 - MAJOR PROJECT (CAPSTONE PROJECT)
# HEART DISEASE PREDICTION USING MACHINE LEARNING
# ============================================================


# ============================================================
# STEP 1: IMPORT REQUIRED LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

from google.colab import files

print("Libraries Imported Successfully!")


# ============================================================
# STEP 2: LOAD HEART DISEASE DATASET
# ============================================================

print("\nUpload Heart Disease CSV Dataset")

uploaded = files.upload()

file_name = next(iter(uploaded))

df = pd.read_csv(file_name)

print("\nFirst Five Rows:")
display(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
display(df.describe())


# ============================================================
# STEP 3: DATA CLEANING
# ============================================================

print("\n========== DATA CLEANING ==========")

# Replace '?' with NaN
df.replace('?', np.nan, inplace=True)

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Remove unnecessary index columns
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

# Identify target column
possible_targets = [
    'target', 'num', 'HeartDisease',
    'heart_disease', 'output', 'condition'
]

target_col = next(
    (col for col in possible_targets if col in df.columns),
    None
)

if target_col is None:
    raise ValueError(
        "Target column not found. Please check the dataset columns."
    )

print("Target Column:", target_col)

# Convert target column to numeric
df[target_col] = pd.to_numeric(
    df[target_col],
    errors='coerce'
)

# Remove rows with missing target values
df.dropna(subset=[target_col], inplace=True)

# Convert target into binary classification
# 0 = No Heart Disease
# 1 = Heart Disease

df[target_col] = (df[target_col] > 0).astype(int)

# Convert remaining columns to numeric wherever possible
for col in df.columns:
    if col != target_col:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset After Cleaning:")
display(df.head())


# ============================================================
# STEP 4: SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop(target_col, axis=1)

y = df[target_col]

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget Distribution:")
print(y.value_counts())


# ============================================================
# STEP 5: FEATURE SCALING AND PREPROCESSING
# ============================================================

# Identify numerical and categorical columns
numeric_features = X.select_dtypes(
    include=['int64', 'float64']
).columns.tolist()

categorical_features = X.select_dtypes(
    include=['object', 'category']
).columns.tolist()

# Numerical preprocessing
numeric_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_pipeline, numeric_features),
    ('cat', categorical_pipeline, categorical_features)
])


# ============================================================
# STEP 6: SPLIT DATASET INTO TRAINING AND TESTING
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# ============================================================
# STEP 7: TRAIN LOGISTIC REGRESSION MODEL
# ============================================================

print("\n========== LOGISTIC REGRESSION ==========")

# Create Logistic Regression Pipeline
logistic_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

# Train Model
logistic_model.fit(X_train, y_train)

# Make Predictions
y_pred_lr = logistic_model.predict(X_test)

# Calculate Prediction Probabilities
y_prob_lr = logistic_model.predict_proba(X_test)[:, 1]

# Evaluate Model
lr_accuracy = accuracy_score(y_test, y_pred_lr)
lr_precision = precision_score(
    y_test, y_pred_lr, zero_division=0
)
lr_recall = recall_score(
    y_test, y_pred_lr, zero_division=0
)

print("\nLogistic Regression Results:")
print("Accuracy:", round(lr_accuracy, 4))
print("Precision:", round(lr_precision, 4))
print("Recall:", round(lr_recall, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr))


# ============================================================
# STEP 8: TRAIN DECISION TREE MODEL
# ============================================================

print("\n========== DECISION TREE ==========")

# Create Decision Tree Pipeline
decision_tree_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ))
])

# Train Model
decision_tree_model.fit(X_train, y_train)

# Make Predictions
y_pred_dt = decision_tree_model.predict(X_test)

# Calculate Prediction Probabilities
y_prob_dt = decision_tree_model.predict_proba(X_test)[:, 1]

# Evaluate Model
dt_accuracy = accuracy_score(y_test, y_pred_dt)
dt_precision = precision_score(
    y_test, y_pred_dt, zero_division=0
)
dt_recall = recall_score(
    y_test, y_pred_dt, zero_division=0
)

print("\nDecision Tree Results:")
print("Accuracy:", round(dt_accuracy, 4))
print("Precision:", round(dt_precision, 4))
print("Recall:", round(dt_recall, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_dt))


# ============================================================
# STEP 9: CONFUSION MATRIX - LOGISTIC REGRESSION
# ============================================================

cm_lr = confusion_matrix(y_test, y_pred_lr)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm_lr,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['No Disease', 'Heart Disease'],
    yticklabels=['No Disease', 'Heart Disease']
)

plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")

plt.show()


# ============================================================
# STEP 10: CONFUSION MATRIX - DECISION TREE
# ============================================================

cm_dt = confusion_matrix(y_test, y_pred_dt)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm_dt,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=['No Disease', 'Heart Disease'],
    yticklabels=['No Disease', 'Heart Disease']
)

plt.title("Decision Tree - Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")

plt.show()


# ============================================================
# STEP 11: ROC CURVE VISUALIZATION
# ============================================================

# Logistic Regression ROC
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
roc_auc_lr = auc(fpr_lr, tpr_lr)

# Decision Tree ROC
fpr_dt, tpr_dt, _ = roc_curve(y_test, y_prob_dt)
roc_auc_dt = auc(fpr_dt, tpr_dt)

plt.figure(figsize=(8, 5))

plt.plot(
    fpr_lr,
    tpr_lr,
    label=f'Logistic Regression (AUC = {roc_auc_lr:.2f})'
)

plt.plot(
    fpr_dt,
    tpr_dt,
    label=f'Decision Tree (AUC = {roc_auc_dt:.2f})'
)

plt.plot(
    [0, 1],
    [0, 1],
    'k--',
    label='Random Classifier'
)

plt.title("ROC Curve - Heart Disease Prediction")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()
plt.show()


# ============================================================
# STEP 12: COMPARE BOTH MODELS
# ============================================================

comparison = pd.DataFrame({
    'Model': ['Logistic Regression', 'Decision Tree'],
    'Accuracy': [lr_accuracy, dt_accuracy],
    'Precision': [lr_precision, dt_precision],
    'Recall': [lr_recall, dt_recall],
    'ROC-AUC': [roc_auc_lr, roc_auc_dt]
})

print("\n========== MODEL COMPARISON ==========")
display(comparison)

# Visualize Model Accuracy
plt.figure(figsize=(7, 5))

sns.barplot(
    data=comparison,
    x='Model',
    y='Accuracy'
)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.show()


# ============================================================
# STEP 13: PREDICT HEART DISEASE FOR A SAMPLE PATIENT
# ============================================================

print("\n========== SAMPLE PATIENT PREDICTION ==========")

# Take one patient from the test dataset
sample_patient = X_test.iloc[[0]]

# Predict using Logistic Regression
prediction = logistic_model.predict(sample_patient)

probability = logistic_model.predict_proba(sample_patient)[0][1]

print("\nPatient Details:")
display(sample_patient)

print("\nPrediction Result:")

if prediction[0] == 1:
    print("Model Prediction: Likely Heart Disease")
else:
    print("Model Prediction: No Heart Disease Predicted")

print("Predicted Probability of Heart Disease:",
      round(probability * 100, 2), "%")


# ============================================================
# STEP 14: FINAL PROJECT SUMMARY
# ============================================================

print("\n========== FINAL PROJECT SUMMARY ==========")

print("1. Heart Disease Dataset Loaded Successfully.")
print("2. Missing Values and Duplicate Records Handled.")
print("3. Feature Scaling and Encoding Completed.")
print("4. Logistic Regression Model Trained.")
print("5. Decision Tree Model Trained.")
print("6. Accuracy, Precision and Recall Evaluated.")
print("7. Confusion Matrices Generated.")
print("8. ROC Curves Visualized.")
print("9. Both Models Compared.")
print("10. Sample Patient Prediction Completed.")

print("\nHEART DISEASE PREDICTION PROJECT COMPLETED!")

# ============================================================
# END OF CAPSTONE PROJECT
# ============================================================