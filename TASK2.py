import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("Housing_data_uncleaned.csv")
print("FIRST 5 ROWS BEFORE CLEANING:")
print(df.head())
print("\n--------------------------------------------\n")
df['area'] = df['area'].astype(str).str.replace(" sqft", "", regex=False)
df['area'] = pd.to_numeric(df['area'], errors='coerce')

cat_cols = ['mainroad','guestroom','basement','hotwaterheating','airconditioning','prefarea','furnishingstatus']
for col in cat_cols:
    df[col] = df[col].astype(str).str.lower().str.strip()
df['furnishingstatus'] = df['furnishingstatus'].replace({'furnished':'furnished','semi-furnished':'semi-furnished','unfurnished':'unfurnished'})
df.drop_duplicates(inplace=True)
num_cols = ['area','bedrooms','bathrooms','stories','parking']
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5*IQR
upper = Q3 + 1.5*IQR
df['price'] = np.where(df['price']>upper, upper, np.where(df['price']<lower, lower, df['price']))

binary_cols = ['mainroad','guestroom','basement','hotwaterheating','airconditioning','prefarea']
for col in binary_cols:
    df[col] = df[col].map({'yes':1,'no':0})

df = pd.get_dummies(df, columns=['furnishingstatus'], drop_first=True)
df.to_csv("Housing_data_cleaned_final.csv", index=False)
print("FIRST 5 ROWS AFTER CLEANING:")
print(df.head())
print("\n--------------------------------------------\n")
plt.figure(figsize=(12,7))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
dist_cols = ['price','area']
for col in dist_cols:
    plt.figure(figsize=(7,4))
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.show()
scatter_cols = ['area','bathrooms']
for col in scatter_cols:
    plt.figure(figsize=(7,4))
    sns.scatterplot(data=df, x=col, y='price')
    plt.title(f"{col} vs Price")
    plt.xlabel(col)
    plt.ylabel("Price")
    plt.show()
box_cols = ['mainroad','airconditioning']
for col in box_cols:
    plt.figure(figsize=(7,4))
    sns.boxplot(x=df[col], y=df['price'])
    plt.title(f"{col} vs Price")
    plt.xlabel(col)
    plt.ylabel("Price")
    plt.show()




