import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# =========================
# Load Dataset
# =========================

df = pd.read_csv("Iris.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Remove Id column if present
if 'Id' in df.columns:
    df = df.drop('Id', axis=1)

# =========================
# Pair Plot Visualization
# =========================

sns.pairplot(df, hue='Species')
plt.savefig("pairplot.png")
plt.close()
# =========================
# Encode Target Variable
# =========================

encoder = LabelEncoder()
df['Species'] = encoder.fit_transform(df['Species'])

# =========================
# Features and Target
# =========================

X = df.drop('Species', axis=1)
y = df['Species']

# =========================
# Train-Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# Train Model
# =========================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# Prediction
# =========================

y_pred = model.predict(X_test)

# =========================
# Accuracy
# =========================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

# =========================
# Classification Report
# =========================

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =========================
# Confusion Matrix
# =========================
# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("confusion_matrix.png")
plt.show()
# =========================
# Predict New Sample
# =========================

sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(sample)

print(
    "\nPredicted Species:",
    encoder.inverse_transform(prediction)[0]
)