import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. SETTING UP THE DATA
# Creating a dummy dataset (In a real project, use pd.read_csv('file.csv'))
data = {
    'OrderID': range(1, 101),
    'Product': np.random.choice(['Laptop', 'Phone', 'Tablet', 'Monitor', 'Headphones'], 100),
    'Sales': np.random.randint(100, 1500, 100),
    'Quantity': np.random.randint(1, 10, 100),
    'Region': np.random.choice(['North', 'South', 'East', 'West'], 100),
    'Profit': np.random.randint(-200, 500, 100),
    'Date': pd.date_range(start='2025-01-01', periods=100, freq='D')
}

df = pd.DataFrame(data)

# 2. INITIAL DATA INSPECTION
print("--- FIRST 5 ROWS ---")
print(df.head())

print("\n--- DATA TYPES & MISSING VALUES ---")
print(df.info())

print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

# 3. DATA CLEANING
# Checking for nulls (and dropping or filling them if they existed)
df.dropna(inplace=True) 

# 4. EXPLORATORY VISUALIZATIONS
plt.style.use('ggplot')
plt.figure(figsize=(15, 10))

# A. Univariate Analysis: Distribution of Sales
plt.subplot(2, 2, 1)
sns.histplot(df['Sales'], kde=True, color='skyblue')
plt.title('Distribution of Sales')

# B. Bivariate Analysis: Sales by Product Category
plt.subplot(2, 2, 2)
sns.barplot(x='Product', y='Sales', data=df, estimator=np.mean, palette='magma')
plt.title('Average Sales per Product')

# C. Bivariate Analysis: Profit vs Sales (Scatter Plot)
plt.subplot(2, 2, 3)
sns.scatterplot(x='Sales', y='Profit', hue='Region', data=df, s=100)
plt.title('Sales vs Profit by Region')

# D. Multivariate Analysis: Correlation Heatmap
plt.subplot(2, 2, 4)
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix')

plt.tight_layout()
plt.show()

# 5. KEY INSIGHTS (The "Analyst" part)
total_sales = df['Sales'].sum()
top_region = df.groupby('Region')['Sales'].sum().idxmax()

print(f"\n--- ANALYST REPORT ---")
print(f"Total Revenue Generated: ${total_sales}")
print(f"The highest performing region is: {top_region}")