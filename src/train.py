# train_model.py
import pandas as pd
import os
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

# 1. Load dataset
csv_path = os.path.join("..", "raw", "train.csv")
df = pd.read_csv(csv_path)

# 1a. Clean column names
df.columns = df.columns.str.strip().str.lower()

# 1b. Auto-detect price column
price_cols = [col for col in df.columns if 'price' in col]
if not price_cols:
    raise ValueError("No column containing 'price' found in the dataset.")
target_col = price_cols[0]
print(f"Using target column: {target_col}")

# 2. Features (X) and Target (y)
X = df.drop(target_col, axis=1)
y = pd.to_numeric(df[target_col], errors='raise')

# 2a. Handle missing values safely (no inplace)
for col in X.select_dtypes(include=['int64', 'float64']).columns:
    X[col] = X[col].fillna(X[col].median())

for col in X.select_dtypes(include='object').columns:
    X[col] = X[col].fillna(X[col].mode()[0])

# 2b. Handle categorical features
categorical_cols = X.select_dtypes(include='object').columns
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns

# Split categorical columns by cardinality
low_card_cols = [col for col in categorical_cols if X[col].nunique() < 20]
high_card_cols = [col for col in categorical_cols if X[col].nunique() >= 20]

# One-hot encode low-cardinality features
X_low_card = pd.get_dummies(X[low_card_cols], drop_first=True)

# Label encode high-cardinality features
X_high_card = X[high_card_cols].apply(lambda col: LabelEncoder().fit_transform(col))

# Combine all features
X = pd.concat([X[numeric_cols], X_low_card, X_high_card], axis=1)

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Define models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42)
}

results = {}

# 5. Train & Evaluate
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results[name] = {"RMSE": rmse, "MAE": mae, "R2": r2}
    print(f"{name}: RMSE={rmse:.2f}, MAE={mae:.2f}, R2={r2:.2f}")

# 6. Pick best model based on RMSE
best_model_name = min(results, key=lambda x: results[x]["RMSE"])
best_model = models[best_model_name]
best_model.fit(X_train, y_train)
print(f"Best model: {best_model_name}")

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/best_model.pkl")
print("Saved best model to models/best_model.pkl")

# 7. Plot model comparison
metrics = ["RMSE", "MAE", "R2"]
for metric in metrics:
    plt.figure(figsize=(6,4))
    plt.bar(results.keys(), [results[m][metric] for m in results], color='skyblue')
    plt.ylabel(metric)
    plt.title(f"Model Comparison - {metric}")
    plt.show()
