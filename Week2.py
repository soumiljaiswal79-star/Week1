# ============================================================
# ASSIGNMENTS + MINI PROJECT 2
# HOUSE PRICE PREDICTION MODEL
# ============================================================


# ============================================================
# STEP 1: IMPORT REQUIRED LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    confusion_matrix,
    classification_report
)

from google.colab import files

print("Libraries Imported Successfully!")


# ============================================================
# STEP 2: UPLOAD BOTH DATASETS
# ============================================================

print("Upload HousePrices.csv and Titanic.csv")

uploaded = files.upload()

house_df = pd.read_csv('HousePrices.csv')
titanic_df = pd.read_csv('Titanic.csv')

print("\nHouse Prices Dataset:")
display(house_df.head())

print("\nTitanic Dataset:")
display(titanic_df.head())


# ============================================================
# ASSIGNMENT 1:
# BUILD LINEAR REGRESSION MODEL ON HOUSING DATASET
# ============================================================

print("\n========== ASSIGNMENT 1 ==========")

# Display dataset information
print("\nDataset Information:")
house_df.info()

# Display statistical summary
print("\nStatistical Summary:")
display(house_df.describe())

# Separate features and target
X_house = house_df.drop('SalePrice', axis=1)
y_house = house_df['SalePrice']

# Identify numerical and categorical columns
numeric_features = X_house.select_dtypes(
    include=['int64', 'float64']
).columns

categorical_features = X_house.select_dtypes(
    include=['object']
).columns

# Preprocessing numerical data
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Preprocessing categorical data
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# Create Linear Regression Pipeline
linear_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', LinearRegression())
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_house, y_house,
    test_size=0.2,
    random_state=42
)

# Train Linear Regression Model
linear_model.fit(X_train, y_train)

# Predict house prices
y_pred = linear_model.predict(X_test)

# Evaluate model
print("\nLinear Regression Results:")
print("R2 Score:", r2_score(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("Root Mean Squared Error:",
      np.sqrt(mean_squared_error(y_test, y_pred)))

print("\nActual vs Predicted Prices:")
results = pd.DataFrame({
    'Actual Price': y_test.values,
    'Predicted Price': y_pred
})

display(results.head(10))


# ============================================================
# ASSIGNMENT 2:
# TRAIN LOGISTIC REGRESSION ON TITANIC DATASET
# FOR SURVIVAL PREDICTION
# ============================================================

print("\n========== ASSIGNMENT 2 ==========")

# Display dataset
print("\nTitanic Dataset:")
display(titanic_df.head())

# Select useful features
titanic_features = [
    'Pclass', 'Sex', 'Age', 'SibSp',
    'Parch', 'Fare', 'Embarked'
]

X_titanic = titanic_df[titanic_features]
y_titanic = titanic_df['Survived']

# Identify numerical and categorical columns
num_cols = X_titanic.select_dtypes(
    include=['int64', 'float64']
).columns

cat_cols = X_titanic.select_dtypes(
    include=['object']
).columns

# Numerical preprocessing
num_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical preprocessing
cat_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine preprocessing
titanic_preprocessor = ColumnTransformer(transformers=[
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols)
])

# Create Logistic Regression Model
logistic_model = Pipeline(steps=[
    ('preprocessor', titanic_preprocessor),
    ('model', LogisticRegression(max_iter=1000))
])

# Split dataset
X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
    X_titanic,
    y_titanic,
    test_size=0.2,
    random_state=42,
    stratify=y_titanic
)

# Train Logistic Regression Model
logistic_model.fit(X_train_t, y_train_t)

# Predict survival
y_pred_t = logistic_model.predict(X_test_t)

# Evaluate model
print("\nLogistic Regression Results:")

print("Accuracy:",
      accuracy_score(y_test_t, y_pred_t))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test_t, y_pred_t))

print("\nClassification Report:")
print(classification_report(y_test_t, y_pred_t))

# Visualize confusion matrix
plt.figure(figsize=(6, 4))

sns.heatmap(
    confusion_matrix(y_test_t, y_pred_t),
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Titanic Survival Prediction")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# ============================================================
# MINI PROJECT 2:
# HOUSE PRICE PREDICTION MODEL
# ============================================================

print("\n========== MINI PROJECT 2 ==========")

# TASK 1: TRAIN LINEAR REGRESSION MODEL

print("\nTraining Linear Regression Model...")

# The model trained in Assignment 1 is reused here.
print("Model Trained Successfully!")

# TASK 2: PREDICT HOUSE PRICES

print("\nPredicted House Prices:")

house_predictions = linear_model.predict(X_test)

prediction_df = pd.DataFrame({
    'Actual Price': y_test.values,
    'Predicted Price': house_predictions
})

display(prediction_df.head(10))

# Predict price of a single house
sample_house = X_test.iloc[[0]]

single_prediction = linear_model.predict(sample_house)

print("\nPredicted Price of Sample House:")
print("Rs.", round(single_prediction[0], 2))


# TASK 3: EVALUATE R2 SCORE

r2 = r2_score(y_test, house_predictions)

print("\nModel Evaluation:")
print("R2 Score:", r2)

print("Mean Absolute Error:",
      mean_absolute_error(y_test, house_predictions))

print("Root Mean Squared Error:",
      np.sqrt(mean_squared_error(y_test, house_predictions)))


# TASK 4: PLOT PREDICTED VS ACTUAL VALUES

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    house_predictions,
    alpha=0.6
)

# Perfect prediction reference line
min_price = min(y_test.min(), house_predictions.min())
max_price = max(y_test.max(), house_predictions.max())

plt.plot(
    [min_price, max_price],
    [min_price, max_price],
    'r--'
)

plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")

plt.show()


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n========== FINAL RESULTS ==========")

print("\n1. Linear Regression Model Trained Successfully.")
print("2. Logistic Regression Model Trained Successfully.")
print("3. House Prices Predicted Successfully.")
print("4. Titanic Survival Predicted Successfully.")
print("5. R2 Score Evaluated Successfully.")
print("6. Actual vs Predicted Graph Generated Successfully.")

print("\nALL ASSIGNMENTS AND MINI PROJECT 2 COMPLETED!")

# ============================================================
# END OF PROGRAM
# ============================================================