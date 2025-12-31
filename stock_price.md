## Stock Price Prediction using LSTM
## Project Description

This project predicts stock prices using historical closing price data.
An LSTM (Long Short-Term Memory) neural network is used for prediction and Matplotlib is used for visualization.

The system trains the model on past stock prices, predicts future prices, and shows a comparison between actual and predicted prices.

## Technologies Used

1.Python
2.pandas
3numpy
4.scikit-learn
5.matplotlib
6.TensorFlow / Keras

## Model Used

LSTM (Long Short-Term Memory) Neural Network

## How the Project Works

1.Load historical stock price data from a CSV file.

2.Use the Close price column for prediction.

3.Scale the data between 0 and 1 using MinMaxScaler.

4.Prepare training data using past 60 days to predict the next day.

5.Build the LSTM model with two LSTM layers and Dropout layers.

6.Train the model using adam optimizer and mean_squared_error loss.

7.Prepare test data (last 30 days) for prediction.

8.Predict stock prices and convert them back to original scale.

9.Plot actual vs predicted stock prices using Matplotlib.

## Installation Steps

Install Python

Install required libraries using the following commands:

pip install numpy pandas matplotlib scikit-learn tensorflow

## How to Run the Project

Place your stock CSV file (e.g., AAPL.csv) in the project folder.

Open the project folder in VS Code or any IDE.

Run the Python file:

python stock_price_lstm.py


A graph will open showing actual and predicted stock prices.

## Output

Graph showing stock price prediction

Blue line: Actual closing prices

Red line: Predicted prices

Forecast for the last 30 days in the dataset

## Applications

Financial market analysis

Stock price forecasting

Investment decision support

Algorithmic trading

## Conclusion

This project demonstrates how LSTM networks can be used to predict stock prices based on historical data.
It provides a simple approach to visualize and understand stock price trends.