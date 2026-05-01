"""
Advanced B.Tech Final Year Project: Attention-Enhanced Ensemble Stock Prediction
Demo Stock: RELIANCE.NS (Reliance Industries)

Features:
- Bidirectional LSTM with Multi-Head Attention
- GRU Ensemble
- Adaptive Feature Weighting
- Hyperparameter Tuning (Keras Tuner)
- Monte Carlo Dropout for Uncertainty Quantification
- Real-time/Simulated Sentiment Analysis

Requirements:
pip install tensorflow pandas numpy yfinance scikit-learn matplotlib keras-tuner nltk seaborn
"""

import os
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Bidirectional, MultiHeadAttention, LayerNormalization, Flatten, concatenate, Layer
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import keras_tuner as kt
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Download VADER lexicon for sentiment analysis
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    print("Downloading NLTK VADER lexicon...")
    nltk.download('vader_lexicon', quiet=True)

# ==========================================
# 1. DATA COLLECTION & SENTIMENT
# ==========================================
def get_stock_data(ticker="RELIANCE.NS", start="2015-01-01", end="2024-01-01"):
    print(f"Downloading historical data for {ticker}...")
    df = yf.download(ticker, start=start, end=end, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

def get_realtime_sentiment(ticker):
    """
    Fetches real-time news via yfinance and calculates a VADER sentiment score.
    Used for inference/real-time prediction.
    """
    try:
        tkr = yf.Ticker(ticker)
        news = tkr.news
        sia = SentimentIntensityAnalyzer()
        if not news:
            return 0.0 # Neutral if no news found
            
        scores = []
        for article in news:
            title = article.get('title', '')
            if title:
                scores.append(sia.polarity_scores(title)['compound'])
        return np.mean(scores) if scores else 0.0
    except Exception as e:
        print(f"Warning: Could not fetch live sentiment: {e}")
        return 0.0

def add_advanced_features(df):
    print("Engineering features: Technical Indicators & Sentiment...")
    # 1. Standard Indicators
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    rs = up.ewm(com=13, adjust=False).mean() / down.ewm(com=13, adjust=False).mean()
    df['RSI'] = 100 - (100 / (1 + rs))
    
    df['MACD'] = df['Close'].ewm(span=12, adjust=False).mean() - df['Close'].ewm(span=26, adjust=False).mean()
    
    sma20 = df['Close'].rolling(window=20).mean()
    std20 = df['Close'].rolling(window=20).std()
    df['Upper_Band'] = sma20 + (std20 * 2)
    df['Lower_Band'] = sma20 - (std20 * 2)
    
    # 2. Simulated Historical Sentiment
    # Since historical news requires a paid API, we simulate a sentiment feature 
    # that has a slight correlation with recent 3-day returns to mimic market psychology.
    np.random.seed(42)
    returns = df['Close'].pct_change(3).fillna(0)
    # Scale returns and add Gaussian noise, clip between -1 (Negative) and 1 (Positive)
    df['Sentiment'] = np.clip(returns.values.flatten() * 10 + np.random.normal(0, 0.3, len(df)), -1.0, 1.0)
    
    df.dropna(inplace=True)
    return df

def prepare_data(df, window_size=60, split_ratio=0.8):
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'RSI', 'MACD', 'Upper_Band', 'Lower_Band', 'Sentiment']
    
    data = df[features].values
    
    # Normalize features to [0, 1]
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    target_idx = features.index('Close')
    
    X, y = [], []
    for i in range(window_size, len(scaled_data)):
        X.append(scaled_data[i-window_size:i])
        y.append(scaled_data[i, target_idx])
        
    X, y = np.array(X), np.array(y)
    
    split_idx = int(len(X) * split_ratio)
    dates = df.index[window_size:]
    
    return (X[:split_idx], X[split_idx:], 
            y[:split_idx], y[split_idx:], 
            scaler, target_idx, 
            dates[:split_idx], dates[split_idx:])

# ==========================================
# 2. CUSTOM LAYERS
# ==========================================
class MCDropout(Dropout):
    """
    Monte Carlo Dropout layer for Uncertainty Quantification.
    Unlike standard Dropout, this remains active during inference.
    """
    def call(self, inputs, training=None):
        return super().call(inputs, training=True)

class FeatureAttention(Layer):
    """
    Adaptive Feature Weighting Layer.
    Learns to dynamically weight technical indicators based on overall importance.
    """
    def __init__(self, **kwargs):
        super(FeatureAttention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.feature_weights = self.add_weight(
            name="feature_weights",
            shape=(input_shape[-1],),
            initializer="ones",
            trainable=True,
        )
        super(FeatureAttention, self).build(input_shape)

    def call(self, inputs):
        # Softmax ensures weights sum to 1
        weights = tf.nn.softmax(self.feature_weights)
        return inputs * weights

# ==========================================
# 3. MODEL ARCHITECTURE (With Keras Tuner)
# ==========================================
def build_advanced_model(hp, input_shape=(60, 10)):
    """Builds the Attention-BiLSTM + GRU Ensemble Model optimized by Keras Tuner"""
    inputs = Input(shape=input_shape)
    
    # Adaptive Feature Weighting
    weighted_inputs = FeatureAttention()(inputs)
    
    # Search space definition
    dropout_rate = hp.Float('dropout_rate', min_value=0.1, max_value=0.4, step=0.1)
    
    # --- BRANCH 1: Attention-Enhanced BiLSTM ---
    lstm_units = hp.Int('lstm_units', min_value=32, max_value=128, step=32)
    bilstm_out = Bidirectional(LSTM(lstm_units, return_sequences=True))(weighted_inputs)
    bilstm_out = MCDropout(dropout_rate)(bilstm_out)
    
    # Multi-Head Attention over time steps
    num_heads = hp.Int('num_heads', min_value=2, max_value=4, step=2)
    attention_out = MultiHeadAttention(num_heads=num_heads, key_dim=lstm_units)(bilstm_out, bilstm_out)
    attention_out = LayerNormalization()(attention_out + bilstm_out) # Residual connection
    
    # Pool to get a single context vector
    attention_pooled = Flatten()(attention_out)
    bilstm_branch = Dense(64, activation='relu')(attention_pooled)
    
    # --- BRANCH 2: Standard GRU ---
    gru_units = hp.Int('gru_units', min_value=32, max_value=64, step=32)
    gru_out = tf.keras.layers.GRU(gru_units, return_sequences=False)(weighted_inputs)
    gru_out = MCDropout(dropout_rate)(gru_out)
    gru_branch = Dense(32, activation='relu')(gru_out)
    
    # --- ENSEMBLE COMBINATION ---
    # Combine the complex pattern recognition of Attention-BiLSTM with the robust GRU
    merged = concatenate([bilstm_branch, gru_branch])
    merged = MCDropout(dropout_rate)(merged)
    
    outputs = Dense(1, activation='linear')(merged)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    learning_rate = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss='mse')
    
    return model

def build_attention_extraction_model(input_shape):
    """
    Simplified, non-tuned duplicate of the BiLSTM branch specifically designed 
    to extract the raw attention scores for visualization purposes.
    """
    inputs = Input(shape=input_shape)
    weighted_inputs = FeatureAttention()(inputs)
    bilstm_out = Bidirectional(LSTM(64, return_sequences=True))(weighted_inputs)
    
    mha = MultiHeadAttention(num_heads=2, key_dim=64)
    attention_out, attention_scores = mha(bilstm_out, bilstm_out, return_attention_scores=True)
    
    attention_pooled = Flatten()(attention_out)
    outputs = Dense(1)(attention_pooled)
    
    model = Model(inputs=inputs, outputs=[outputs, attention_scores])
    model.compile(optimizer='adam', loss=['mse', None])
    return model

# ==========================================
# 4. UNCERTAINTY QUANTIFICATION & VISUALIZATION
# ==========================================
def predict_with_uncertainty(model, X, n_iter=50):
    """
    Runs model inference multiple times with Monte Carlo Dropout active.
    Returns the mean prediction and the standard deviation (uncertainty).
    """
    print(f"Running {n_iter} stochastic inference passes for uncertainty quantification...")
    predictions = []
    for _ in range(n_iter):
        preds = model.predict(X, verbose=0)
        predictions.append(preds)
    
    predictions = np.array(predictions)
    mean_preds = predictions.mean(axis=0)
    std_preds = predictions.std(axis=0)
    return mean_preds, std_preds

def plot_uncertainty(dates, actual, mean_pred, std_pred, ticker):
    plt.figure(figsize=(14, 7))
    plt.plot(dates, actual, label='Actual Price', color='black', linewidth=1.5)
    plt.plot(dates, mean_pred, label='Mean Prediction (Ensemble)', color='blue', linestyle='--')
    
    # Calculate bounds for 95% Confidence Interval (~2 std devs)
    upper_bound = mean_pred + (1.96 * std_pred)
    lower_bound = mean_pred - (1.96 * std_pred)
    
    plt.fill_between(dates, lower_bound.flatten(), upper_bound.flatten(), 
                     color='blue', alpha=0.2, label='95% Confidence Interval')
    
    plt.title(f'{ticker} Stock Prediction with Uncertainty Bounds (MCD)', fontsize=16)
    plt.xlabel('Date')
    plt.ylabel('Price (INR)')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('advanced_uncertainty_plot.png')
    plt.close()

def plot_attention_heatmap(attention_scores):
    """Visualizes the attention weights matrix"""
    # attention_scores shape: (batch_size, num_heads, seq_len, seq_len)
    # Average across batch and heads to get a 2D matrix
    avg_attention = np.mean(attention_scores, axis=(0, 1))
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(avg_attention, cmap='inferno', xticklabels=10, yticklabels=10)
    plt.title('Multi-Head Attention Weights (Self-Attention over 60 Days)', fontsize=14)
    plt.xlabel('Target Day (t)', fontsize=12)
    plt.ylabel('Source Context Day (t-x)', fontsize=12)
    plt.tight_layout()
    plt.savefig('advanced_attention_heatmap.png')
    plt.close()

# ==========================================
# MAIN EXECUTION PIPELINE
# ==========================================
if __name__ == "__main__":
    TICKER = "RELIANCE.NS"
    WINDOW_SIZE = 60
    
    print("\n--- PHASE 1: Data Processing ---")
    raw_df = get_stock_data(TICKER, start="2018-01-01", end="2024-01-01")
    df = add_advanced_features(raw_df)
    
    (X_train, X_test, y_train, y_test, 
     scaler, target_idx, dates_train, dates_test) = prepare_data(df, window_size=WINDOW_SIZE)
    
    print(f"Data Prepared. Features utilized: {X_train.shape[2]}")
    
    print("\n--- PHASE 2: Bayesian Hyperparameter Optimization ---")
    # Wrap model builder for Keras Tuner
    def build_hp_model(hp):
        return build_advanced_model(hp, input_shape=(X_train.shape[1], X_train.shape[2]))

    tuner = kt.BayesianOptimization(
        build_hp_model,
        objective='val_loss',
        max_trials=3, # Kept intentionally low for local hardware execution time
        executions_per_trial=1,
        directory='hyperparam_tuning',
        project_name='stock_attention_ensemble',
        overwrite=True # Overwrite previous tuning sessions
    )
    
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    # Execute the search
    tuner.search(X_train, y_train, epochs=10, validation_split=0.2, callbacks=[early_stop], verbose=1)
    
    print("\n--- PHASE 3: Training Optimal Ensemble Architecture ---")
    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    print(f"Optimal Configuration Found:\n- BiLSTM Units: {best_hps.get('lstm_units')}\n- GRU Units: {best_hps.get('gru_units')}\n- Attention Heads: {best_hps.get('num_heads')}\n- Dropout: {best_hps.get('dropout_rate')}")
    
    best_model = tuner.hypermodel.build(best_hps)
    best_model.fit(X_train, y_train, epochs=25, validation_split=0.1, callbacks=[early_stop], verbose=1)
    
    print("\n--- PHASE 4: Probabilistic Inference (MCD) ---")
    mean_pred_scaled, std_pred_scaled = predict_with_uncertainty(best_model, X_test, n_iter=30)
    
    # Inverse Transformation to Real Prices
    dummy_actual = np.zeros((len(y_test), X_train.shape[2]))
    dummy_actual[:, target_idx] = y_test
    actual = scaler.inverse_transform(dummy_actual)[:, target_idx]
    
    dummy_pred = np.zeros((len(mean_pred_scaled), X_train.shape[2]))
    dummy_pred[:, target_idx] = mean_pred_scaled[:, 0]
    mean_pred = scaler.inverse_transform(dummy_pred)[:, target_idx]
    
    # Standard deviation mapping (difference between upper bound and mean)
    dummy_upper = np.zeros((len(std_pred_scaled), X_train.shape[2]))
    dummy_upper[:, target_idx] = mean_pred_scaled[:, 0] + std_pred_scaled[:, 0]
    upper_bound = scaler.inverse_transform(dummy_upper)[:, target_idx]
    std_pred = upper_bound - mean_pred
    
    rmse = np.sqrt(mean_squared_error(actual, mean_pred))
    mape = np.mean(np.abs((actual - mean_pred) / actual)) * 100
    r2 = r2_score(actual, mean_pred)
    
    print(f"\n=> Final Ensemble Metrics:")
    print(f"   RMSE: ₹{rmse:.2f}")
    print(f"   MAPE: {mape:.2f}%")
    print(f"   R² Score: {r2:.4f}")
    
    print("\n--- PHASE 5: Advanced Visualizations ---")
    plot_uncertainty(dates_test, actual, mean_pred, std_pred, TICKER)
    
    # Train extraction model briefly to capture attention weights
    print("Generating Attention Heatmap...")
    attn_model = build_attention_extraction_model((X_train.shape[1], X_train.shape[2]))
    attn_model.fit(X_train, y_train, epochs=3, verbose=0)
    _, attention_scores = attn_model.predict(X_test[:10]) # Get scores for a batch
    plot_attention_heatmap(attention_scores)
    
    print("\n--- PHASE 6: Real-Time Sentiment Integration ---")
    live_sentiment = get_realtime_sentiment(TICKER)
    status = "Positive" if live_sentiment > 0.05 else "Negative" if live_sentiment < -0.05 else "Neutral"
    print(f"Current Live News Sentiment for {TICKER}: {live_sentiment:.4f} ({status})")
    
    print("\n✅ PROJECT UPGRADE COMPLETE!")
    print("Files generated: `advanced_uncertainty_plot.png`, `advanced_attention_heatmap.png`.")
