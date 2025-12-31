# ===============================
# Stock Price Prediction using LSTM
# ===============================

# Step 1: Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Step 2: Load dataset
data = pd.read_csv("AAPL.csv")   # Put your stock CSV file name here
data = data[['Close']]           # Use only Close price

# Step 3: Scale the data (0 to 1)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Step 4: Create training data
X = []
y = []
time_step = 60   # Use past 60 days data

for i in range(time_step, len(scaled_data)):
    X.append(scaled_data[i-time_step:i, 0])
    y.append(scaled_data[i, 0])

X, y = np.array(X), np.array(y)

# Reshape for LSTM (samples, time steps, features)
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# Step 5: Build LSTM model
model = Sequential()

model.add(LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], 1)))
model.add(Dropout(0.2))

model.add(LSTM(units=50))
model.add(Dropout(0.2))

model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

# Step 6: Train the model
model.fit(X, y, epochs=5, batch_size=32)

# Step 7: Prepare test data (last 30 days)
test_data = scaled_data[-(time_step + 30):]
X_test = []

for i in range(time_step, len(test_data)):
    X_test.append(test_data[i-time_step:i, 0])

X_test = np.array(X_test)
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

# Step 8: Predict stock prices
predicted_prices = model.predict(X_test)
predicted_prices = scaler.inverse_transform(predicted_prices)

# Step 9: Plot results
real_prices = data.values[-30:]

plt.figure(figsize=(10, 5))
plt.plot(real_prices, color='blue', label='Actual Price')
plt.plot(predicted_prices, color='red', label='Predicted Price')
plt.title("Stock Price Prediction using LSTM")
plt.xlabel("Days")
plt.ylabel("Stock Price")
plt.legend()
#plt.show()
