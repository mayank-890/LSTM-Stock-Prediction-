# Attention-Enhanced Ensemble Stock Prediction

A deep learning system for stock price forecasting using a Bidirectional LSTM with Multi-Head Attention, GRU ensemble, Monte Carlo Dropout uncertainty quantification, and real-time sentiment analysis.

Built as a final year B.Tech project. Demo stock: **RELIANCE.NS (Reliance Industries)**

---

## Architecture Overview

```
Raw OHLCV Data + Technical Indicators + Sentiment
        ↓
  Adaptive Feature Weighting (FeatureAttention Layer)
        ↓
  ┌─────────────────────┬──────────────────┐
  │  BiLSTM Branch      │   GRU Branch     │
  │  + MultiHead        │   (robust trend  │
  │    Attention        │    detection)    │
  │  + Residual Conn.   │                  │
  └─────────────────────┴──────────────────┘
        ↓ concatenate
  Ensemble Dense Layer
        ↓
  Price Prediction + Uncertainty Bounds (MCD)
```

---

## Features

- **Bidirectional LSTM + Multi-Head Attention** — captures long-range temporal dependencies in both directions with a residual connection
- **GRU Ensemble Branch** — complementary model for robust trend detection
- **Adaptive Feature Weighting** — custom `FeatureAttention` layer learns to dynamically weight each technical indicator
- **Monte Carlo Dropout (MCD)** — dropout active at inference time; 30–50 stochastic passes produce a mean prediction + 95% confidence interval
- **Bayesian Hyperparameter Tuning** — Keras Tuner optimizes LSTM units, GRU units, attention heads, dropout rate, and learning rate
- **Real-Time Sentiment** — live news fetched via `yfinance`, scored with NLTK VADER
- **Attention Heatmap Visualization** — self-attention weights across 60-day window rendered as a heatmap

---

## Technical Indicators Used

| Indicator | Description |
|---|---|
| RSI | Relative Strength Index (momentum) |
| MACD | Moving Average Convergence Divergence |
| Bollinger Bands | Upper/Lower bands (volatility) |
| Sentiment | VADER score from live/simulated news |

---

## Project Structure

```
├── advanced_stock_prediction.py   # Main pipeline
├── advanced_uncertainty_plot.png  # Output: prediction + confidence interval
├── advanced_attention_heatmap.png # Output: attention weights heatmap
└── hyperparam_tuning/             # Keras Tuner trial logs
```

---

## Setup

```bash
pip install tensorflow pandas numpy yfinance scikit-learn matplotlib keras-tuner nltk seaborn
```

```bash
python advanced_stock_prediction.py
```

---

## Pipeline Phases

| Phase | Description |
|---|---|
| 1 | Data collection (yfinance) + feature engineering |
| 2 | Bayesian hyperparameter search (3 trials) |
| 3 | Training optimal ensemble architecture (25 epochs) |
| 4 | Monte Carlo Dropout inference (30 passes) |
| 5 | Uncertainty plot + attention heatmap generation |
| 6 | Real-time sentiment fetch + classification |

---

## Output Metrics

```
RMSE  : ₹ (Root Mean Squared Error in INR)
MAPE  : % (Mean Absolute Percentage Error)
R²    : (Coefficient of Determination)
```

---

## Sample Output

**Uncertainty Plot** — actual vs predicted price with 95% confidence interval shaded

**Attention Heatmap** — which past days the model attends to most when predicting the next step

---

## Key Design Decisions

**Why BiLSTM + GRU ensemble?**
BiLSTM captures bidirectional context; GRU is computationally lighter and captures shorter-term trends robustly. Ensembling both reduces variance.

**Why Monte Carlo Dropout?**
Standard models output a single point prediction with no confidence signal. MCD treats the model as a Bayesian approximation — multiple stochastic forward passes give a distribution over predictions, which is more honest and useful for risk-aware decisions.

**Why simulated historical sentiment?**
Real historical news sentiment requires a paid API. The simulation correlates weakly with 3-day returns + Gaussian noise — sufficient to test the pipeline architecture end-to-end.

---

## Requirements

- Python 3.8+
- TensorFlow 2.x
- Internet connection (for yfinance data + live sentiment)

---

## Author

**Harsh Joshi**  
B.Tech CSE (AI/ML) — IILM University, Greater Noida (IBM Collaboration)  
[LinkedIn](#) | [GitHub](#)
