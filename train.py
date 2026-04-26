import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

# Load data
df = pd.read_csv("HR-Employee-Attrition.csv")

# Drop unnecessary columns
df.drop(['EmployeeCount','EmployeeNumber','Over18','StandardHours'], axis=1, inplace=True)

# Handle missing values
for col in df.select_dtypes(include=np.number):
    df[col].fillna(df[col].median(), inplace=True)

for col in df.select_dtypes(include='object'):
    df[col].fillna(df[col].mode()[0], inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

# Target encoding
df['Attrition'] = df['Attrition'].map({'Yes':1, 'No':0})

# One-hot encoding
df = pd.get_dummies(df, drop_first=True)

# Split
X = df.drop('Attrition', axis=1)
y = df['Attrition']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# SMOTE
smote = SMOTE()
X_train, y_train = smote.fit_resample(X_train, y_train)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save files
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(X.columns.tolist(), open("columns.pkl", "wb"))

print("✅ Model trained and saved successfully!")