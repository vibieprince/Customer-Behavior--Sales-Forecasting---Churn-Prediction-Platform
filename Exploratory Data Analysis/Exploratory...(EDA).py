import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/master dataset.csv")

# Ensure date type
df['date'] = pd.to_datetime(df['date'])

print("\n===== BASIC INFO =====")
print(df.info())

print("\n===== SAMPLE DATA =====")
print(df.head())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DESCRIPTIVE STATS =====")
print(df.describe(include='all'))

customer_sales = df.groupby('user_id')['total_amount'].sum().sort_values(ascending=False)
print("\nTop Spending Customers:\n", customer_sales.head())


category_revenue = df.groupby('category')['total_amount'].sum().sort_values(ascending=False)
print("\nRevenue by Category:\n", category_revenue)


top_products = df.groupby('title')['total_amount'].sum().sort_values(ascending=False).head(10)
print("\nTop 10 Products by Revenue:\n", top_products)


daily_sales = df.groupby('date')['total_amount'].sum()

plt.figure(figsize=(14,5))
plt.plot(daily_sales.index, daily_sales.values)
plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Revenue")
plt.tight_layout()
plt.show()


plt.figure(figsize=(12,5))
sns.countplot(data=df, x="category", order=df["category"].value_counts().index)
plt.title("Order Count by Category")
plt.xticks(rotation=45)
plt.show()


plt.figure(figsize=(10,5))
sns.histplot(df["discount_percentage"], kde=True, bins=30)
plt.title("Discount Percentage Distribution")
plt.show()


plt.figure(figsize=(10,5))
sns.histplot(df["price"], kde=True, bins=40)
plt.title("Product Price Distribution")
plt.show()


plt.figure(figsize=(10,8))
sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


brand_sales = df.groupby("brand")["total_amount"].sum().sort_values(ascending=False).head(15)
plt.figure(figsize=(12,5))
sns.barplot(x=brand_sales.index, y=brand_sales.values)
plt.title("Top 15 Brands by Revenue")
plt.xticks(rotation=45)
plt.show()


orders_per_customer = df.groupby('user_id')['cart_id'].count()

plt.figure(figsize=(10,5))
sns.histplot(orders_per_customer, bins=20, kde=True)
plt.title("Order Count Distribution Per Customer")
plt.show()
