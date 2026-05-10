!pip install -q kagglehub

import kagglehub
import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

path = kagglehub.dataset_download(
    "uciml/german-credit"
)

print("Dataset Downloaded Successfully")
print("Dataset Path :", path)

print("\nFiles in Dataset Folder\n")
print(os.listdir(path))

df = pd.read_csv(path + "/german_credit_data.csv")

print("\nFirst 5 Rows\n")
print(df.head())

print("\nDataset Shape\n")
print(df.shape)

print("\nColumn Names\n")
print(df.columns)

print("\nDataset Information\n")
print(df.info())

print("\nMissing Values\n")
print(df.isnull().sum())

df = df.dropna()

print("\nDataset After Removing Missing Values\n")
print(df.shape)

label_encoder = LabelEncoder()

for column in df.columns:
    if df[column].dtype == 'object':
        df[column] = label_encoder.fit_transform(df[column])

target_column = df.columns[-1]

print("\nTarget Column :", target_column)

print("\nStatistical Summary\n")
print(df.describe())

plt.figure(figsize=(6,5))

df[target_column].value_counts().plot(kind='bar')

plt.title("Credit Risk Count")
plt.xlabel("Risk Category")
plt.ylabel("Count")

plt.show()

plt.figure(figsize=(6,5))

plt.hist(df['Age'], bins=10)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.show()

plt.figure(figsize=(6,5))

plt.scatter(
    df['Credit amount'],
    df['Duration']
)

plt.title("Credit Amount vs Duration")
plt.xlabel("Credit Amount")
plt.ylabel("Duration")

plt.show()

plt.figure(figsize=(6,5))

plt.boxplot(df['Credit amount'])

plt.title("Box Plot of Credit Amount")

plt.show()

X = df.drop(target_column, axis=1)
y = df[target_column]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape :", X_train.shape)
print("Testing Data Shape :", X_test.shape)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy")
print(round(accuracy * 100, 2), "%")

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix\n")
print(cm)

plt.figure(figsize=(6,5))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()

plt.title("Confusion Matrix")

plt.show()

feature_importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

feature_importance = feature_importance.sort_values(
    ascending=False
)

print("\nFeature Importance\n")
print(feature_importance)

plt.figure(figsize=(8,5))

feature_importance.plot(kind='bar')

plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")

plt.show()

sample_data = [X.iloc[0].values]

prediction = model.predict(sample_data)

print("\nCustom Prediction Result\n")

print("Predicted Class :", prediction[0])

if prediction[0] == 1:
    print("Customer is Low Credit Risk")
else:
    print("Customer is High Credit Risk")

print("\nProject Completed Successfully")
