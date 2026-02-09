# ----------------------------
# Cell 1: Import libraries
# ----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# ----------------------------
# Cell 2: Load the dataset
# ----------------------------
# Assuming dataset is loaded into 'data' DataFrame
# data = pd.read_csv('insurance.csv')  # Example if file needs to be loaded

# Display first rows
data.head()

# ----------------------------
# Cell 3: Preprocessing
# ----------------------------
# Convert categorical features to numbers using one-hot encoding
categorical_features = ['sex', 'smoker', 'region']

encoder = OneHotEncoder(sparse=False)
encoded_features = encoder.fit_transform(data[categorical_features])
encoded_df = pd.DataFrame(encoded_features, columns=encoder.get_feature_names_out(categorical_features))

# Drop original categorical columns and concatenate encoded columns
data_numeric = pd.concat([data.drop(columns=categorical_features), encoded_df], axis=1)

# Split features and labels
X = data_numeric.drop(columns=['expenses'])
y = data_numeric['expenses']

# Split into training and test datasets (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features for better training
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------
# Cell 4: Build the model
# ----------------------------
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dense(64, activation='relu'),
    Dense(1)  # Single output for regression
])

model.compile(optimizer='adam', loss='mean_absolute_error', metrics=['mean_absolute_error'])
model.summary()

# ----------------------------
# Cell 5: Train the model
# ----------------------------
history = model.fit(
    X_train_scaled, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    verbose=1
)

# ----------------------------
# Cell 6: Evaluate the model
# ----------------------------
loss, mae = model.evaluate(X_test_scaled, y_test, verbose=2)
print(f"\nMean Absolute Error on test dataset: ${mae:.2f}")

# ----------------------------
# Cell 7: Predict and plot
# ----------------------------
y_pred = model.predict(X_test_scaled).flatten()

plt.figure(figsize=(8,8))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
plt.xlabel('Actual Expenses')
plt.ylabel('Predicted Expenses')
plt.title('Predicted vs Actual Healthcare Expenses')
plt.show()
