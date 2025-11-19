import pandas as pd

# -------------------------
# 1. Load your clean CSVs
# -------------------------
users = pd.read_csv("data/users.csv")        # columns: id, age, gender, city, state
products = pd.read_csv("data/products.csv")  # columns: id, title, category, price, discountpercentage, ...
carts = pd.read_csv("data/carts.csv")        # columns: cart_id, user_id, product_id, quantity, discount_percentage

# -------------------------
# 2. Rename ID columns for consistent merging
# -------------------------
users = users.rename(columns={"id": "user_id"})
products = products.rename(columns={"id": "product_id"})

# -------------------------
# 3. Merge carts with products on product_id
# -------------------------
cart_products = carts.merge(
    products,
    on="product_id",
    how="left"
)

# -------------------------
# 4. Merge with users on user_id
# -------------------------
master_df = cart_products.merge(
    users,
    on="user_id",
    how="left"
)

# -------------------------
# 5. Save final master dataset
# -------------------------
master_df.to_csv("master_dataset.csv", index=False)

print("Merging complete!")
print("Final dataset shape:", master_df.shape)
print(master_df.head())
