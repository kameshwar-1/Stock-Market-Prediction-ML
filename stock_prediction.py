import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score,RocCurveDisplay 

df = pd.read_csv("RELIANCE.NS_daily.csv", skiprows=[1,2])
df = df.rename(columns={"Price":"Date"})
df["Date"] = pd.to_datetime(df["Date"]) 
print(df.head(10))
print(df.columns)
# calculate the percentage change in close price from one day  to the next
df["return_ld"] = df["Close"].pct_change()
# 5 and  10 days (moving) average of the close price 
df["Ma_5"] = df["Close"].rolling(5).mean()
df["Ma_10"] = df["Close"].rolling(10).mean()
#Calculates 5-day rolling standard deviation of daily returns.
df["votatility_5"] = df["return_ld"].rolling(5).std()
#ratio between short terms Ma_5 & long terms Ma_10
df["MA_Ratio"] = df["Ma_5"]/df["Ma_10"]
# compare today-closing  to future(next)day-closing ( binary prediction)
df['future_close'] = df["Close"].shift(-1)
df["y"] = (df["future_close"]>df["Close"]).astype(int)

#Model hypothesis
#removes rows where any feature is NaN.
df=df.dropna().reset_index(drop=True)
# make a list
feature = ["return_ld","Ma_5","Ma_10","votatility_5","MA_Ratio"]
x = df[feature].copy()
y = df["y"].copy()

# hold out last 250 trading days as test
test_days = 250 
x_train = x.iloc[:-test_days]
x_test=x.iloc[-test_days:]
y_train = y.iloc[:-test_days]
y_test = y.iloc[-test_days:]

# scikit learn
pipe = Pipeline([("scaler", StandardScaler()),("lr",LogisticRegression(max_iter = 500,solver = 'lbfgs'))])
# value of lamda as define in the andrew ng course in apllying the cost funtion  to regularization 
param_grid = {"lr__C": [0.01, 0.1, 0.15, 5, 10]}  # C = 1/lambda
#spliting data into 5 folds
tscv = TimeSeriesSplit(n_splits=5)

grid = GridSearchCV(pipe, param_grid, cv=tscv, scoring="accuracy", n_jobs=-1)
grid.fit(x_train, y_train)

print("Best C:", grid.best_params_["lr__C"])#  is dictionary that wins the race in accuracy 
print("Train acc (cv best):", grid.best_score_)#the output (accuracy) achieved by that input. likw what percentage of c fit to dat like 52 % or else'

#
#Picks the best C (best_params_).
#Re-trains the whole pipeline (scaler + logistic regression) on the entire training set (X_train, y_train) with that best C.
print("Test acc:", grid.best_estimator_.score(x_test, y_test)) 

# best model 
best_model = grid.best_estimator_
#predict (0 or 1)
#if P^ = sigmoid function is equal to or greater than  0.5 than 1 or else 0 .
y_pred = best_model.predict(x_test)

y_proba = best_model.predict_proba(x_test)[:,1]


#Metrices
print("Accuracy:", accuracy_score(y_test,y_pred))# overall correctness
print("Precision:",precision_score(y_test,y_pred))# avoid false alarms 
print("Recall:",recall_score(y_test,y_pred))# avoid missing real UPs
print("F1-score:",f1_score(y_test,y_pred))#balances precision/recall
print("ROC-AUC:",roc_auc_score(y_test,y_proba))# how well probabilities seperate Up vs Down
# 
# confusion matrix 

cm  = confusion_matrix(y_test,y_pred)
plt.imshow(cm, cmap="Blues")
plt.title("confusion matrix")
plt.colorbar()
plt.xticks([0,1], ["Pred Down","Pred UP"])
plt.yticks([0,1],["Actual DOWN", "Actual UP"])
for i in  range (2):
    for j in range(2):
        plt.text(j,i,cm[i,j],ha ="center", va = "center", color = "red")
plt.show()
#test of confusion matrix
import numpy as np
print("Actual DOWN count:", np.sum(y_test==0))
print("Actual UP count  :", np.sum(y_test==1))
print("Pred DOWN count  :", np.sum(y_pred==0))
print("Pred UP count    :", np.sum(y_pred==1))
print("Confusion matrix:\n", cm)

#roc curve
#ROC tries all thresholds from 0 to 1:
#Threshold = 0.9 → model only predicts UP when very confident. FPR ↓, TPR ↓.
#Threshold = 0.1 → model predicts UP very often. FPR ↑, TPR ↑.
RocCurveDisplay.from_estimator(best_model, x_test, y_test)
plt.show()

# visualizing prediction on price chart
plot_df = x_test.copy()
plot_df["Date"] = df["Date"].iloc[-len(x_test):].values
plot_df["Close"] = df["Close"].iloc[-len(x_test):].values
plot_df["Pred"] = y_pred

#creates dataframe for plotting:
plt.figure(figsize=(12,6))
plt.plot(plot_df["Date"],plot_df["Close"], label="Close Price")

# add markers " ^ and v"
plt.scatter(plot_df.loc[plot_df["Pred"]==1, "Date"], plot_df.loc[plot_df["Pred"]==1, "Close"], marker="^", color="g", label="Pred UP")
plt.scatter(plot_df.loc[plot_df["Pred"]==0, "Date"], plot_df.loc[plot_df["Pred"]==0, "Close"], marker="v", color="r", label="Pred DOWN")

#chart with predictions overlaid on stock price history.
plt.title("Predicted UP/DOWN vs Close Price")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.legend()
plt.show()
