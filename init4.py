import pandas as pd

# Load master dataset with realistic dates
df = pd.read_csv("data/master_dataset.csv")

df['date'] = pd.to_datetime(df['date'])
df['total_amount'] = df['price'] * df['quantity']

# ----- TRUE DAILY AGGREGATION -----
daily = df.groupby('date')['total_amount'].sum().reset_index()

# ----- CREATE FULL DATE RANGE -----
full_range = pd.date_range(start=daily['date'].min(),
                           end=daily['date'].max(),
                           freq='D')

full_df = pd.DataFrame({'date': full_range})

# merge and fill missing with 0 (no sales that day)
daily_full = full_df.merge(daily, on='date', how='left')
daily_full['total_amount'] = daily_full['total_amount'].fillna(0)

daily_full.to_csv("daily_sales_fixed.csv", index=False)

print("✔ Fixed daily_sales.csv created: daily_sales_fixed.csv")


#0E4C92  (Dark Blue)
#1976D2  (Primary Blue)
#52A5F5  (Light Blue)
#F5F5F5  (Background Gray)
#FFFFFF  (Cards Background)
#FF9800  (Accent Orange)
#43A047  (Green KPIs)
#E53935  (Churn Red)
