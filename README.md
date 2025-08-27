# Stock Market Movement Prediction using Machine Learning

This project applies "Logistic Regression with Regularization" to predict "next-day stock price movement (Up/Down)" using historical stock data.

# Features:-
Data: Daily OHLCV (Open, High, Low, Close, Volume) for Reliance stock (from Yahoo Finance).
Feature Engineering:
 Daily return (% change)
 Moving Averages (5-day, 10-day)
 5-day rolling volatility
 Ratio of short-term MA to long-term MA
Binary Label:  
  1 - Tomorrow's close > Today's close (UP)  
  0 - Otherwise (DOWN)


# Methodology
1. Preprocess stock data (cleaning, feature engineering).
2. Split into "training" and "testing" (last 250 days as test set)
3. Build ML pipeline:
    -'StandardScaler' - feature normalization
   - 'LogisticRegression' - trained with regularization, tuned by 'GridSearchCV'
4. Evaluate with multiple metrics:
   - Accuracy, Precision, Recall, F1-score
   - ROC-AUC
   - Confusion Matrix
5. Visualize predictions on actual stock price chart.


# Results:
- Best Regularization (C): 0.1  
- Train Accuracy (CV best): ~51.6%  
- Test Accuracy: ~ 50%  
- Precision:~49.6%  
- Recall: 100%  
- F1-score: ~0.66  
- ROC-AUC: ~0.51  


#  Key Insights
- The model predicts "UP almost all the time", leading to:
  - "High Recall (100%)" - catches every UP day.
  - "Low Precision (~49%)"- many false alarms on DOWN days.
- Overall accuracy ~50% → close to random guessing, showing that stock market movements are highly noisy.  
- Despite poor predictive power, the project demonstrates the "end-to-end ML workflow":
  - Feature engineering  
  - Cross-validation  
  - Regularization  
  - Multiple evaluation metrics  
  - Clear visualizations  



# Visualization:-
- Confusion Matrix  
- ROC Curve  
- Predictions overlayed on Close Price (green = Pred UP, red = Pred DOWN)

---

# How to Run:-

Clone repository:-
git clone https://github.com/kameshwar-1/Stock-Market-Prediction-ML.git
cd Stock-Market-Prediction-ML

Run project:-
python stock_prediction.py
