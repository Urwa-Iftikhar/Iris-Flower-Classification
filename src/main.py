import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------

data_path = "data/Iris.csv"

df = pd.read_csv(data_path)

print("=" * 50)
print("IRIS FLOWER CLASSIFICATION")
print("=" * 50)

print("\nDataset loaded successfully!")
print(f"Dataset shape: {df.shape}")

print("\nFirst 5 rows:")
print(df.head())


# --------------------------------------------------
# 2. Basic Data Information
# --------------------------------------------------

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nSpecies Distribution:")
print(df["Species"].value_counts())


# --------------------------------------------------
# 3. Data Preprocessing
# --------------------------------------------------

# Remove unnecessary Id column
df = df.drop(columns=["Id"])

# Separate features and target
X = df.drop(columns=["Species"])
y = df["Species"]

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget Classes:")
print(y.unique())


# --------------------------------------------------
# 4. Train-Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 5. Feature Scaling
# --------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# --------------------------------------------------
# 6. Train Machine Learning Model
# --------------------------------------------------

model = LogisticRegression(max_iter=200)

model.fit(X_train_scaled, y_train)

print("\nModel training completed successfully!")


# --------------------------------------------------
# 7. Make Predictions
# --------------------------------------------------

y_pred = model.predict(X_test_scaled)


# --------------------------------------------------
# 8. Model Evaluation
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# --------------------------------------------------
# 9. Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()

plt.show()


# --------------------------------------------------
# 10. Feature Visualization
# --------------------------------------------------

plt.figure(figsize=(8, 6))

sns.scatterplot(
    data=df,
    x="PetalLengthCm",
    y="PetalWidthCm",
    hue="Species",
    s=80
)

plt.title("Iris Species Based on Petal Measurements")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.tight_layout()

plt.show()


# --------------------------------------------------
# 11. Sample Prediction
# --------------------------------------------------

sample = [[
    5.1,  # Sepal Length
    3.5,  # Sepal Width
    1.4,  # Petal Length
    0.2   # Petal Width
]]

sample_scaled = scaler.transform(sample)

prediction = model.predict(sample_scaled)

print("\n" + "=" * 50)
print("SAMPLE PREDICTION")
print("=" * 50)

print("\nInput:")
print("Sepal Length: 5.1 cm")
print("Sepal Width : 3.5 cm")
print("Petal Length: 1.4 cm")
print("Petal Width : 0.2 cm")

print(f"\nPredicted Species: {prediction[0]}")

print("\nProject completed successfully!")