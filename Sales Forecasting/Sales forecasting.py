import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("Feature Engineering/daily_sales.csv")   # generated earlier
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

train = df.iloc[:-30] # Training for last 30 days as test
test = df.iloc[-30:]

train_ts = train.set_index('date')['total_amount']
test_ts  = test.set_index('date')['total_amount']


import itertools
import statsmodels.api as sm

p = d = q = range(0, 2)
seasonal_p = seasonal_d = seasonal_q = range(0, 2)
seasonal_period = [7]

best_aic = np.inf
best_order = None
best_seasonal = None

for params in itertools.product(p, d, q):
    for seasonal_params in itertools.product(seasonal_p, seasonal_d, seasonal_q, seasonal_period):
        try:
            model = sm.tsa.statespace.SARIMAX(
                train_ts,
                order=params,
                seasonal_order=seasonal_params,
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit()

            if model.aic < best_aic:
                best_aic = model.aic
                best_order = params
                best_seasonal = seasonal_params

        except:
            continue

print("\nBest SARIMAX Model:")
print("Order:", best_order)
print("Seasonal:", best_seasonal)
print("AIC:", best_aic)


# TRAIN FINAL MODEL
final_model = sm.tsa.statespace.SARIMAX(
    train_ts,
    order=best_order,
    seasonal_order=best_seasonal,
    enforce_stationarity=False,
    enforce_invertibility=False
).fit()

print("\nModel Summary:")
print(final_model.summary())

# Predict on test set
test_pred = final_model.predict(start=test_ts.index[0], end=test_ts.index[-1])

# Evaluation Metrices
from sklearn.metrics import mean_absolute_error, mean_squared_error

mae = mean_absolute_error(test_ts, test_pred)
rmse = np.sqrt(mean_squared_error(test_ts, test_pred))
mape = np.mean(np.abs((test_ts - test_pred) / test_ts)) * 100

print("\nModel Performance:")
print("MAE :", mae)
print("RMSE:", rmse)
print("MAPE:", mape, "%")


# Forecast next 30 days
future_forecast = final_model.predict(
    start=df['date'].max() + pd.Timedelta(days=1),
    end=df['date'].max() + pd.Timedelta(days=30)
)

forecast_df = pd.DataFrame({
    'date': future_forecast.index,
    'forecasted_sales': future_forecast.values
})


forecast_df.to_csv("Sales Forecasting/sarimax_forecast_next_30_days.csv", index=False)
print("Saved: sarimax_forecast_next_30_days.csv")

combined = df.copy()
combined['type'] = 'actual'
forecast_df['type'] = 'forecast'

final_combined = pd.concat([combined, forecast_df], ignore_index=True)
final_combined.to_csv("Sales Forecasting/sales_forecast_for_powerbi.csv", index=False)

print("Saved: sales_forecast_for_powerbi.csv")

