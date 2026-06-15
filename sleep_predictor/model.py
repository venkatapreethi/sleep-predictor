import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Dataset load pannudhu
df = pd.read_csv("dataset.csv")

# Features (input)
X = df[['Sleep Duration', 'Stress Level', 'Screen Time', 'Exercise']]

# Target (output)
y = df['Sleep Quality']

# Train & Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model create pannudhu
model = RandomForestClassifier()

# Train pannudhu
model.fit(X_train, y_train)

# Model save pannudhu
pickle.dump(model, open("sleep_model.pkl", "wb"))

print("✅ Model trained and saved as sleep_model.pkl")