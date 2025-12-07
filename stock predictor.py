import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# --- 1. Synthetic Data Creation (Replace with your actual data loading) ---
# Create a DataFrame with a 'Close' price that trends upwards
data = {'Close': np.arange(100, 150)}
df = pd.DataFrame(data)

# --- 2. Data Preprocessing (Creating Features and Target) ---
# X (Feature): Current Closing Price
# y (Target): Closing Price of the NEXT day
df['Target'] = df['Close'].shift(-1) # Shift the 'Close' column up by 1 row

# Drop the last row which has NaN for 'Target'
df.dropna(inplace=True)

X = df[['Close']]
y = df['Target']

# Split data (we typically only use a train/test split for time series, 
# but for simple Linear Regression, this is fine)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# --- 3. Model Training ---
model = LinearRegression()
model.fit(X_train, y_train)

print("Model Trained Successfully.")

# --- 4. Prediction and Evaluation ---
y_pred = model.predict(X_test)

# Calculate the Mean Squared Error (MSE)
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse:.2f}")

# Example of a next-day prediction
last_price = X['Close'].iloc[-1]
next_day_prediction = model.predict([[last_price]])
print(f"Predicted next-day price based on {last_price}: ${next_day_prediction[0]:.2f}")
