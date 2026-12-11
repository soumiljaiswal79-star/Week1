


# ============================================================
# STEP 1: IMPORT REQUIRED LIBRARIES AND LOAD DATASET
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from google.colab import files

# Upload Titanic Dataset
uploaded = files.upload()

# Load Dataset
df = pd.read_csv('train.csv')

print("TITANIC DATASET")
display(df.head())


# ============================================================
# ASSIGNMENT 1: LOAD DATASET AND SUMMARIZE BASIC STATISTICS
# ============================================================

print("\n========== ASSIGNMENT 1 ==========")

# Display first five rows
print("\nFirst 5 Rows:")
display(df.head())

# Display dataset information
print("\nDataset Information:")
df.info()

# Display statistical summary
print("\nStatistical Summary:")
display(df.describe())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns)


# ============================================================
# ASSIGNMENT 2: HANDLE MISSING DATA USING MEAN/MEDIAN
# ============================================================

print("\n========== ASSIGNMENT 2 ==========")

# Check missing values before imputation
print("\nMissing Values Before Imputation:")
print(df.isnull().sum())

# Mean Imputation
df['Age_Mean'] = df['Age'].fillna(df['Age'].mean())

# Median Imputation
df['Age_Median'] = df['Age'].fillna(df['Age'].median())

# Display original and imputed values
print("\nOriginal Age Column:")
display(df[['Age']].head(10))

print("\nAge After Mean Imputation:")
display(df[['Age_Mean']].head(10))

print("\nAge After Median Imputation:")
display(df[['Age_Median']].head(10))

# Check missing values after imputation
print("\nMissing Values After Imputation:")
print(df[['Age_Mean', 'Age_Median']].isnull().sum())


# ============================================================
# ASSIGNMENT 3: ENCODE CATEGORICAL VARIABLES
# USING LABELENCODER AND ONEHOTENCODER
# ============================================================

print("\n========== ASSIGNMENT 3 ==========")

# Label Encoding for Sex
le = LabelEncoder()

df['Sex_Label'] = le.fit_transform(df['Sex'])

print("\nLabel Encoded Sex:")
display(df[['Sex', 'Sex_Label']].head())

# One Hot Encoding for Embarked
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

# Fill missing values before encoding
embarked_data = df[['Embarked']].fillna('S')

encoded_data = ohe.fit_transform(embarked_data)

# Convert encoded data into DataFrame
encoded_df = pd.DataFrame(
    encoded_data,
    columns=ohe.get_feature_names_out(['Embarked']),
    index=df.index
)

print("\nOne Hot Encoded Embarked:")
display(encoded_df.head())


# ============================================================
# MINI PROJECT 1:
# TITANIC SURVIVAL PREDICTION - DATA CLEANING PROJECT
# ============================================================

print("\n========== MINI PROJECT 1 ==========")


# STEP 1: DISPLAY ORIGINAL DATASET

print("\nOriginal Dataset:")
display(df.head())

print("\nOriginal Dataset Information:")
df.info()


# STEP 2: CHECK MISSING VALUES

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# Visualize missing values
plt.figure(figsize=(10, 5))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')

plt.title("Missing Values in Titanic Dataset")
plt.show()


# STEP 3: CLEAN MISSING DATA

# Create a separate copy for mini project
cleaned_df = pd.read_csv('train.csv')

# Fill Age missing values using Median
cleaned_df['Age'] = cleaned_df['Age'].fillna(
    cleaned_df['Age'].median()
)

# Fill Embarked missing values using Mode
cleaned_df['Embarked'] = cleaned_df['Embarked'].fillna(
    cleaned_df['Embarked'].mode()[0]
)

# Fill Fare missing values using Median
cleaned_df['Fare'] = cleaned_df['Fare'].fillna(
    cleaned_df['Fare'].median()
)

# Drop Cabin column due to large number of missing values
cleaned_df.drop('Cabin', axis=1, inplace=True)

print("\nMissing Values After Cleaning:")
print(cleaned_df.isnull().sum())


# STEP 4: LABEL ENCODING OF SEX COLUMN

le = LabelEncoder()

cleaned_df['Sex'] = le.fit_transform(cleaned_df['Sex'])

print("\nSex Column After Label Encoding:")
display(cleaned_df[['Sex']].head())


# STEP 5: ONE HOT ENCODING OF EMBARKED COLUMN

ohe = OneHotEncoder(
    sparse_output=False,
    handle_unknown='ignore'
)

encoded = ohe.fit_transform(cleaned_df[['Embarked']])


encoded_df = pd.DataFrame(
    encoded,
    columns=ohe.get_feature_names_out(['Embarked']),
    index=cleaned_df.index
)


cleaned_df = pd.concat(
    [cleaned_df.drop('Embarked', axis=1), encoded_df],
    axis=1
)

print("\nDataset After One Hot Encoding:")
display(cleaned_df.head())



plt.figure(figsize=(8, 5))

sns.histplot(
    cleaned_df['Age'],
    bins=30,
    kde=True
)

plt.title("Age Distribution of Titanic Passengers")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.show()



print("\nFinal Cleaned Dataset:")
display(cleaned_df.head(10))

print("\nFinal Dataset Information:")
cleaned_df.info()

print("\nRemaining Missing Values:")
print(cleaned_df.isnull().sum())

print("\nFinal Dataset Shape:")
print(cleaned_df.shape)




cleaned_df.to_csv(
    'Titanic_Cleaned.csv',
    index=False
)

print("\nTitanic Dataset Successfully Cleaned and Saved!")


files.download('Titanic_Cleaned.csv')


