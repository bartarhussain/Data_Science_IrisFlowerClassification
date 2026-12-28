import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# 2. Load CSV Dataset
df = pd.read_csv("Iris.csv")

print("Dataset Loaded Successfully!")
print(df.head())

# 3. Remove unnecessary column if present
if "Id" in df.columns:
    df = df.drop("Id", axis=1)

# 4. Separate Features and Target
X = df.drop("Species", axis=1)
y = df["Species"]

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Create Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 7. Train Model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# 8. Make Predictions
y_pred = model.predict(X_test)

# 9. Evaluate Model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 10. Confusion Matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.title("Iris Flower Classification")
plt.show()

# 11. Predict New Flower
new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=X.columns
)

prediction = model.predict(new_flower)

print("\nNew Flower Prediction:", prediction[0])
