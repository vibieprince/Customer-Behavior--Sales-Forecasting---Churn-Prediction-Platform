import pandas as pd
import numpy as np

# Load master dataset
df = pd.read_csv("data/master_dataset.csv")

# Step 1: Unique carts
unique_carts = df['cart_id'].unique()

# Step 2: Generate a date range (2 years)
date_range = pd.date_range(start="2023-01-01", end="2024-12-31", freq="D")

# Step 3: Create weights for realistic patterns
weights = []

for date in date_range:
    w = 1
    
    # Weekends highly active
    if date.weekday() >= 5:  
        w += 3
        
    # Month end (salary + EMI + ordering peaks)
    if date.day >= 25:
        w += 2
        
    # Festive season (Oct–Dec) — heavy spike
    if date.month in [10, 11, 12]:
        w += 4
        
    # Big sale months (May–July)
    if date.month in [5, 6, 7]:
        w += 2
    
    weights.append(w)

weights = np.array(weights)
weights = weights / weights.sum()  # normalize

# Step 4: Randomly assign realistic dates per cart
np.random.seed(42)  # reproducible
cart_dates = np.random.choice(date_range, size=len(unique_carts), p=weights)

date_map = dict(zip(unique_carts, cart_dates))

# Step 5: Apply to full dataset (same date for all rows of a cart)
df['date'] = df['cart_id'].map(date_map)

# Step 6: Save updated dataset
df.to_csv("master_dataset_with_real_dates.csv", index=False)

df.head()
