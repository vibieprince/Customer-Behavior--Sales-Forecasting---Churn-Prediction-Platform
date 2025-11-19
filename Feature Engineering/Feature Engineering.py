import pandas as pd
import numpy as np

df = pd.read_csv("data/master dataset.csv")
df['date'] = pd.to_datetime(df['date'])

# Creates RFM and behavioral features
customer_df = df.groupby('user_id').agg({
    'total_amount': 'sum',
    'quantity': 'sum',
    'discount_percentage': 'mean',
    'product_id': 'nunique',
    'category': 'nunique',
    'date': ['min', 'max', 'count']
})

customer_df.columns = [
    'total_spent',
    'total_quantity',
    'avg_discount',
    'unique_products',
    'unique_categories',
    'first_purchase',
    'last_purchase',
    'total_orders'
]


customer_df = customer_df.reset_index()


# MOst bought category
most_cat = df.groupby(['user_id', 'category'])['quantity'].sum().reset_index()

most_cat = most_cat.loc[
    most_cat.groupby('user_id')['quantity'].idxmax()
][['user_id', 'category']]

most_cat.columns = ['user_id', 'most_bought_category']

customer_df = customer_df.merge(most_cat, on='user_id', how='left')


# Receny, frequency, monetary
max_date = df['date'].max()

customer_df['recency'] = (max_date - customer_df['last_purchase']).dt.days
customer_df['frequency'] = customer_df['total_orders']
customer_df['monetary'] = customer_df['total_spent']

# IF user didn't bought anything from 90 days --> churned
customer_df['churn_flag'] = (customer_df['recency'] > 90).astype(int)


customer_df.to_csv("Feature Engineering/customer_features.csv", index=False)
print("Saved: customer_features.csv")

# Prodcut Level features
product_df = df.groupby('product_id').agg({
    'title': 'first',
    'brand': 'first',
    'category': 'first',
    'price': 'mean',
    'rating': 'mean',
    'total_amount': 'sum',
    'quantity': 'sum',
    'stock': 'mean'
}).reset_index()

product_df.to_csv("Feature Engineering/product_features.csv", index=False)
print("Saved: product_features.csv")



daily_sales = df.groupby('date')['total_amount'].sum().reset_index()
daily_sales.to_csv("Feature Engineering/daily_sales.csv", index=False)
print("Saved: daily_sales.csv")
