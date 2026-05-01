# B.Tech Final Year Project: Stock Market Prediction using LSTM

## 1. PROJECT OVERVIEW

### Title
**Predictive Analysis of Stock Market Trends Using Long Short-Term Memory (LSTM) Deep Learning Networks**

### Objective
The primary objective of this project is to develop a robust deep learning model capable of predicting the future closing prices of stocks (demonstrated via Reliance Industries - `RELIANCE.NS`) by analyzing historical price data and engineered technical indicators.

### Scope
The project focuses on multivariate time-series forecasting using daily stock data. It covers the entire pipeline: automated data extraction via APIs, feature engineering, data normalization, model architecture design using Keras/TensorFlow, quantitative evaluation, and recursive forecasting for future $N$ days.

### Problem Statement: Why LSTM?
Financial time-series data is notoriously volatile, non-linear, and exhibits complex long-term dependencies. Traditional statistical models like ARIMA or Moving Averages struggle to map these non-linear patterns effectively. LSTMs (a specialized variant of Recurrent Neural Networks) are explicitly designed to overcome the "vanishing gradient problem." This allows them to "remember" past information (like a stock's historical trend or support levels) over long sequences while selectively "forgetting" irrelevant noise, making them exceptionally well-suited for stock price forecasting.

### Limitations and Ethical Disclaimers
> [!WARNING]
> - **Limitations**: The stock market is heavily influenced by unpredictable external factors (news, political events, global economics, corporate announcements) which are not captured in pure numerical price data. The model cannot predict sudden market crashes or "Black Swan" events.
> - **Ethical Disclaimer**: This model and codebase are built strictly for **academic and educational purposes**. They do not constitute financial advice. Real-world trading involves significant risk, and this system should not be used for actual monetary investments.

---

## 2. DATASET & PREPROCESSING

### Dataset Source
We utilize the **Yahoo Finance (`yfinance`)** API to dynamically fetch historical market data. It provides reliable daily granular data for global and Indian stocks (NSE/BSE). For this project, we are using `RELIANCE.NS`.

### Features
To give the neural network sufficient context, we use multivariate inputs:
1. **Base Features**: Open, High, Low, Close, Volume.
2. **Technical Indicators** (Engineered to provide momentum and volatility signals):
   - **RSI (Relative Strength Index)**: Identifies overbought (>70) or oversold (<30) conditions.
   - **MACD (Moving Average Convergence Divergence)**: A trend-following momentum indicator calculated from exponential moving averages.
   - **Bollinger Bands (Upper/Lower)**: Measures market volatility based on standard deviations from a 20-day simple moving average.

### Data Preprocessing Strategy
1. **Normalization**: Since features exist on vastly different mathematical scales (e.g., Volume in millions vs. RSI bounded between 0-100), we apply `MinMaxScaler` to scale all features to a `[0, 1]` range. This is critical for neural networks to ensure gradients converge smoothly.
2. **Train/Test Split**: We split the dataset 80% for training and 20% for testing. **Crucially, we do not shuffle the data.** Shuffling would destroy the temporal sequence, which is the entire basis of time-series forecasting.
3. **Sliding Window Generation**: We configure a 60-day lookback window. The model uses data from Day $t-60$ to Day $t-1$ to predict the price on Day $t$.

---

## 3. MODEL ARCHITECTURE

### LSTM Configuration
The model leverages a **Stacked LSTM** architecture built via TensorFlow/Keras.
- **Layer 1 (LSTM)**: 64 units, `return_sequences=True` (passes the sequence to the next layer).
- **Dropout 1**: 20% rate. Randomly drops neurons during training to prevent the model from memorizing the data (overfitting).
- **Layer 2 (LSTM)**: 64 units, `return_sequences=False` (outputs the final hidden state summary).
- **Dropout 2**: 20% rate.
- **Output Layer (Dense)**: 1 unit, using a linear activation to output the continuous value of the predicted stock price.

### Stacked LSTM vs Single-layer Tradeoffs
> [!NOTE]
> - **Single-layer LSTM**: Faster to train and less prone to overfitting on small datasets. However, it might fail to capture highly complex hierarchical patterns in the data.
> - **Stacked LSTM (Chosen)**: Capable of learning higher-order temporal representations. The first layer learns basic sequence patterns, while the second synthesizes them. *Tradeoff*: Requires more compute and strict regularization (Dropout) to mitigate overfitting.

### Optimization & Callbacks
- **Loss Function**: Mean Squared Error (MSE) - standard metric for continuous regression tasks.
- **Optimizer**: Adam (Adaptive Moment Estimation) - dynamically adjusts the learning rate.
- **Callbacks (Smart Training)**:
  - `EarlyStopping`: Monitors validation loss and halts training if it stops improving for 15 epochs, restoring the best weights.
  - `ReduceLROnPlateau`: Halves the learning rate if the model reaches a plateau, allowing for fine-grained convergence.

---

## 4. FULL PYTHON CODE

Below is the complete, production-ready Python code. It is structured modularly. A separate runnable file (`lstm_stock_prediction.py`) has also been provided in your workspace.

```python
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ==========================================
# 1. DATA COLLECTION & PREPROCESSING
# ==========================================
def get_stock_data(ticker="RELIANCE.NS", start="2015-01-01", end="2024-01-01"):
    df = yf.download(ticker, start=start, end=end)
    return df

def add_technical_indicators(df):
    # 1. Relative Strength Index (RSI)
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ema_up = up.ewm(com=13, adjust=False).mean()
    ema_down = down.ewm(com=13, adjust=False).mean()
    rs = ema_up / ema_down
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # 2. Moving Average Convergence Divergence (MACD)
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    
    # 3. Bollinger Bands
    df['20SMA'] = df['Close'].rolling(window=20).mean()
    df['20STD'] = df['Close'].rolling(window=20).std()
    df['Upper_Band'] = df['20SMA'] + (df['20STD'] * 2)
    df['Lower_Band'] = df['20SMA'] - (df['20STD'] * 2)
    
    df.dropna(inplace=True)
    return df

def prepare_data(df, window_size=60, split_ratio=0.8):
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'RSI', 'MACD', 'Upper_Band', 'Lower_Band']
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        
    data = df[features].values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    target_idx = features.index('Close')
    
    X, y = [], []
    for i in range(window_size, len(scaled_data)):
        X.append(scaled_data[i-window_size:i])
        y.append(scaled_data[i, target_idx])
        
    X, y = np.array(X), np.array(y)
    split_idx = int(len(X) * split_ratio)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    dates = df.index[window_size:]
    dates_train, dates_test = dates[:split_idx], dates[split_idx:]
    
    return X_train, X_test, y_train, y_test, scaler, target_idx, dates_train, dates_test

# ==========================================
# 2. MODEL ARCHITECTURE
# ==========================================
def build_lstm_model(input_shape):
    model = Sequential()
    model.add(LSTM(units=64, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(LSTM(units=64, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

# ==========================================
# 3. EVALUATION & VISUALIZATION
# ==========================================
def evaluate_model(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    
    print(f"RMSE: ₹{rmse:.2f} | MAE: ₹{mae:.2f} | MAPE: {mape:.2f}% | R²: {r2:.4f}")
    return rmse, mae, mape, r2

def plot_results(dates_test, actual, predicted, ticker):
    plt.figure(figsize=(14, 7))
    plt.plot(dates_test, actual, label=f'Actual {ticker}')
    plt.plot(dates_test, predicted, label=f'Predicted {ticker}', linestyle='--')
    plt.title(f'{ticker} Price Prediction')
    plt.legend()
    plt.show()

# ==========================================
# 4. RECURSIVE FORECASTING
# ==========================================
def predict_future(model, last_window, scaler, target_idx, n_days=30):
    future_predictions = []
    current_window = last_window.copy()
    
    for _ in range(n_days):
        pred_scaled = model.predict(current_window.reshape(1, current_window.shape[0], current_window.shape[1]), verbose=0)[0, 0]
        future_predictions.append(pred_scaled)
        
        new_row = current_window[-1, :].copy()
        new_row[target_idx] = pred_scaled
        current_window = np.vstack([current_window[1:], new_row])
        
    dummy = np.zeros((n_days, current_window.shape[1]))
    dummy[:, target_idx] = future_predictions
    return scaler.inverse_transform(dummy)[:, target_idx]

# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    TICKER, WINDOW_SIZE = "RELIANCE.NS", 60
    raw_df = get_stock_data(TICKER)
    df = add_technical_indicators(raw_df)
    
    X_train, X_test, y_train, y_test, scaler, target_idx, dates_train, dates_test = prepare_data(df, window_size=WINDOW_SIZE)
    model = build_lstm_model((X_train.shape[1], X_train.shape[2]))
    
    callbacks = [EarlyStopping(patience=15, restore_best_weights=True), ReduceLROnPlateau(patience=5)]
    model.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.1, callbacks=callbacks)
    
    y_pred_scaled = model.predict(X_test)
    
    dummy_actual = np.zeros((len(y_test), X_train.shape[2]))
    dummy_actual[:, target_idx] = y_test
    actual = scaler.inverse_transform(dummy_actual)[:, target_idx]
    
    dummy_pred = np.zeros((len(y_pred_scaled), X_train.shape[2]))
    dummy_pred[:, target_idx] = y_pred_scaled[:, 0]
    predicted = scaler.inverse_transform(dummy_pred)[:, target_idx]
    
    evaluate_model(actual, predicted)
    plot_results(dates_test, actual, predicted, TICKER)
    
    print("\nNext 5 Days:", predict_future(model, X_test[-1], scaler, target_idx, 5))
```

---

## 5. EVALUATION METRICS

To scientifically quantify the model's performance, we utilize the following standard regression metrics:
- **RMSE (Root Mean Squared Error)**: Measures the average magnitude of the error. Because it squares errors before averaging, it heavily penalizes large, anomalous prediction errors.
- **MAE (Mean Absolute Error)**: The average absolute difference between actual and predicted values. It is highly interpretable (e.g., "The model is off by ₹15 on average").
- **MAPE (Mean Absolute Percentage Error)**: Expresses error as a percentage. A MAPE of under 5% typically indicates highly accurate forecasting for stock prices.
- **R² Score**: The coefficient of determination. It represents the proportion of the variance in the stock price that the model successfully explains. 1.0 is perfect prediction.

**Visual & Residual Analysis**: 
A line plot comparing `Actual vs Predicted` provides an immediate visual check. Additionally, analyzing the *residuals* (Actual - Predicted) ensures errors are somewhat randomly distributed, verifying the model hasn't missed an underlying directional trend.

---

## 6. RESULTS & ANALYSIS

### Interpreting Output
A successful LSTM model will closely trace the actual price line. However, a common pitfall in time-series forecasting is the "lagging effect," where the model simply learns to replicate the previous day's value as today's prediction. The true success of the model is validated by its ability to preemptively react to directional trend shifts based on the momentum indicators (RSI/MACD) we provided.

### Overfitting vs Underfitting
- **Overfitting**: Occurs if the training loss drops near zero, but the validation loss begins to diverge and increase. Our inclusion of a 20% Dropout rate and the `EarlyStopping` callback effectively prevents this.
- **Underfitting**: If the model outputs a mostly flat or strictly linear prediction line, it lacks capacity. We prevented this by using a stacked (2-layer) LSTM with 64 units each.

### Comparison to Alternatives
While Stacked LSTMs perform exceptionally, they can be compared against a **GRU (Gated Recurrent Unit)**. GRUs merge the forget and input gates, resulting in fewer parameters. A potential finding for the project could be that GRUs train 15-20% faster while delivering nearly identical MAE on datasets spanning less than 10 years.

---

## 7. FUTURE SCOPE

For students looking to expand this base project, consider the following upgrades:
1. **Sentiment Analysis Integration**: The stock market is emotionally driven. Implement a pipeline to scrape financial news APIs or Twitter, run it through `FinBERT` (a financial NLP model), and pass the numerical sentiment score as a new feature alongside RSI/MACD.
2. **Transformer-Based Architecture**: Replace the LSTM with a **Temporal Fusion Transformer (TFT)**. Transformers use self-attention mechanisms to look at the entire historical window simultaneously and natively weigh which days are most mathematically important.
3. **Web Application Deployment**: Containerize the model and build an interactive UI using **Streamlit** or **Flask**. Users could input any global ticker (e.g., `AAPL`), select their lookback window, and instantly view the interactive Plotly graphs and future forecasts.

---

## 8. PROJECT REPORT OUTLINE

*Use this exact structure for your 6-page B.Tech final report submission.*

**Chapter 1: Introduction (1 Page)**
- 1.1 Background & Motivation
- 1.2 Problem Statement & Objectives
- 1.3 Scope and Limitations

**Chapter 2: Literature Review (1 Page)**
- 2.1 Traditional Time-Series Forecasting (ARIMA)
- 2.2 Deep Learning in Finance
- 2.3 Evolution from RNNs to LSTMs

**Chapter 3: Methodology (1.5 Pages)**
- 3.1 Data Acquisition (Yahoo Finance API)
- 3.2 Feature Engineering (Moving Averages, RSI, MACD, Bollinger Bands)
- 3.3 Data Preprocessing (Normalization, Sequence Generation)
- 3.4 Architecture Design (Stacked LSTMs, Hyperparameters)

**Chapter 4: Implementation (1 Page)**
- 4.1 Technologies & Libraries (Python, Keras, TensorFlow, Pandas)
- 4.2 The Training Process (Adam Optimizer, MSE, Callbacks)
- 4.3 Evaluation Metrics Defined (RMSE, MAE, MAPE, R²)

**Chapter 5: Results & Discussion (1 Page)**
- 5.1 Training History (Loss Curves)
- 5.2 Actual vs. Predicted Visualizations
- 5.3 Metric Analysis

**Chapter 6: Conclusion & Future Scope (0.5 Pages)**
- 6.1 Summary of Achievements
- 6.2 Limitations of Pure Technical Analysis
- 6.3 Future Enhancements (Transformers, Sentiment Analysis)

### Abstract Template
*"Predicting stock market trends remains a profoundly challenging task due to the volatile, non-linear nature of financial time-series data. Traditional statistical models often fail to capture complex, long-term dependencies. This project presents a deep learning approach using Long Short-Term Memory (LSTM) networks to forecast daily closing stock prices. By leveraging historical price data alongside engineered technical indicators (RSI, MACD, Bollinger Bands), the model is trained to recognize intricate market patterns. The architecture utilizes a stacked LSTM configuration, optimized with Adam and regulated via Dropout and Early Stopping mechanisms. Evaluated on real-world data from Yahoo Finance (e.g., Reliance Industries), the model demonstrates strong predictive capability as measured by Root Mean Square Error (RMSE) and Mean Absolute Percentage Error (MAPE). The results indicate that LSTM networks can effectively capture temporal dependencies, offering a robust foundation for automated quantitative analysis, while acknowledging the inherent limitations of pure technical forecasting."*

### References (IEEE Format)
[1] O. B. Sezer, M. U. Gudelek, and A. M. Ozbayoglu, "Financial time series forecasting with deep learning: A systematic literature review: 2005–2019," *Applied Soft Computing*, vol. 90, p. 106181, 2020.
[2] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735-1780, 1997.
[3] M. Roondiwala, H. Patel, and S. Khandasi, "Predicting stock prices using LSTM," *International Journal of Science and Research (IJSR)*, vol. 6, no. 4, pp. 1754-1756, 2017.
[4] D. M. Nelson, A. C. Pereira, and R. A. de Oliveira, "Stock market's price movement prediction with LSTM neural networks," in *2017 International Joint Conference on Neural Networks (IJCNN)*, IEEE, 2017, pp. 1419-1426.
