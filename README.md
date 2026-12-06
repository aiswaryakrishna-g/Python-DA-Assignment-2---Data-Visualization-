[README_Assignment_2Python DA Assignment 2 - Data Visualization.md](https://github.com/user-attachments/files/35943041/README_Assignment_2Python.DA.Assignment.2.-.Data.Visualization.md)
# Python DA Assignment 2: Data Visualization

**Author:** Aiswarya Krishna G  
**Tool:** Jupyter Notebook (Python 3)  
**Libraries:** Pandas, NumPy, Matplotlib, Seaborn

*Taxis dataset analysis using Matplotlib, Pandas and Seaborn*

---


## 1. Overview

This assignment covers the full data visualization workflow on the **taxis** dataset that ships with Seaborn: loading the data, cleaning missing values, and then building ten different charts. Five charts use Matplotlib / Pandas plotting and five use Seaborn.

| Part | Topic | What is done |
|---|---|---|
| 1 | Load the data | Load the taxis dataset with seaborn |
| 2 | Handle missing values | Check, impute or drop missing data |
| 3 | Matplotlib / Pandas plots | Line, bar, pie, histogram, box plot |
| 4 | Seaborn plots | Count, scatter, heatmap, pair, violin plot |


### Dataset columns

| Column | Meaning |
|---|---|
| pickup, dropoff | Date and time of pickup and dropoff |
| passengers | Number of passengers |
| distance | Trip distance in miles |
| fare, tip, tolls, total | Amounts in dollars |
| payment | Payment method (credit card, cash) |
| pickup_zone, dropoff_zone | Neighbourhood of pickup and dropoff |
| pickup_borough, dropoff_borough | Borough of pickup and dropoff |


### Objectives

- Detect and handle missing values using suitable strategies.
- Convert a text column to datetime and plot a time series.
- Summarise data with groupby and visualise it.
- Choose the right chart for the question: trends, totals, shares, distributions, relationships.
- Use Seaborn for statistical plots such as heatmaps, pair plots and violin plots.


### Setup

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = sns.load_dataset("taxis")
df.head()
```

Run `df.info()` and `df.describe()` to understand the columns and data types before cleaning.


## 2. Handling Missing Values


### Step 1: Check for missing values

```python
print(df.isnull().sum())
```

`isnull()` marks every missing cell and `.sum()` counts them per column. In this dataset the gaps are in the text columns (payment, pickup and dropoff zone, pickup and dropoff borough). The numeric columns have none.


### Step 2: Impute where reasonable

```python
# Numeric columns: median (robust to outliers)
for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())

# Payment method: most frequent value (mode)
df['payment'] = df['payment'].fillna(df['payment'].mode()[0])
```

- **Numeric columns** are filled with the median (or mean).
- **Categorical columns** are filled with the mode, the most common value.
- Payment method is a reasonable candidate because a few rows filled with the most common value barely change the distribution.


### Step 3: Drop rows where the value is critical

```python
df = df.dropna(subset=['pickup_zone', 'dropoff_zone',
                      'pickup_borough', 'dropoff_borough'])
df = df.reset_index(drop=True)

print(df.isnull().sum())   # all zeros
print(df.shape)
```

Pickup and dropoff locations cannot be guessed. Filling them with the mode would wrongly place trips in a location where they did not start or end, and these columns drive the borough charts. Those rows are therefore removed to maintain data integrity.


## 3. Matplotlib / Pandas Plots


### 3.1 Line chart: fare over time

```python
df['pickup'] = pd.to_datetime(df['pickup'])

df_sorted = df.sort_values('pickup')
plt.figure(figsize=(12, 5))
plt.plot(df_sorted['pickup'], df_sorted['fare'], linewidth=0.8)
plt.title("Fare Over Time")
plt.xlabel("Pickup Time")
plt.ylabel("Fare ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

The pickup column is converted to datetime first, as the assignment requires. Sorting by time makes the line run left to right. With thousands of trips the line looks dense, which is normal for this data.


### 3.2 Bar chart: total fare by pickup borough

```python
borough_fare = df.groupby('pickup_borough')['fare'].sum()

borough_fare.plot(kind='bar', color='steelblue', figsize=(8, 5))
plt.title("Total Fare by Pickup Borough")
plt.xlabel("Pickup Borough")
plt.ylabel("Total Fare ($)")
plt.xticks(rotation=0)
plt.show()
```

`groupby` splits the rows by borough and `.sum()` adds the fares in each group. `.plot(kind='bar')` is the Pandas shortcut for a bar chart.


### 3.3 Pie chart: trips by payment method

```python
payment_counts = df['payment'].value_counts()

plt.figure(figsize=(6, 6))
plt.pie(payment_counts, labels=payment_counts.index,
        autopct='%1.1f%%', startangle=90)
plt.title("Trips by Payment Method")
plt.show()
```

`value_counts()` gives the number of trips per payment type, and each count becomes one slice. `autopct` prints the percentage on each slice.


### 3.4 Histogram: distribution of distance

```python
plt.figure(figsize=(8, 5))
plt.hist(df['distance'], bins=30, color='teal', edgecolor='black')
plt.title("Distribution of Trip Distance")
plt.xlabel("Distance (miles)")
plt.ylabel("Number of Trips")
plt.show()
```

`bins` controls the granularity: more bins show more detail but a noisier shape. The edge colour keeps the bars distinct. Most trips are short, with a long tail of longer trips (a right-skewed distribution).


### 3.5 Box plot: tip by pickup borough

```python
df.boxplot(column='tip', by='pickup_borough', figsize=(8, 5))
plt.title("Tip Amount by Pickup Borough")
plt.suptitle("")
plt.xlabel("Pickup Borough")
plt.ylabel("Tip ($)")
plt.show()
```

The box covers the middle 50% of tips, the line inside is the median, and the dots are outliers (unusually large tips). `plt.suptitle("")` removes the extra automatic title.


## 4. Seaborn Plots


### 4.1 Count plot: trips per pickup borough

```python
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='pickup_borough', hue='pickup_borough',
              palette='viridis', legend=False)
plt.title("Number of Trips by Pickup Borough")
plt.xlabel("Pickup Borough")
plt.ylabel("Count of Trips")
plt.show()
```

A count plot counts the rows in each category automatically, so no groupby is needed. Manhattan accounts for the large majority of trips.


### 4.2 Scatter plot: distance vs fare

```python
plt.figure(figsize=(9, 6))
sns.scatterplot(data=df, x='distance', y='fare',
                hue='pickup_borough', alpha=0.6)
plt.title("Distance vs Fare by Pickup Borough")
plt.xlabel("Distance (miles)")
plt.ylabel("Fare ($)")
plt.show()
```

`hue` colours the points by borough and `alpha=0.6` makes overlapping points easier to read. A clear upward trend is expected, since longer trips cost more.


### 4.3 Heatmap: correlation matrix

```python
corr = df[['distance', 'fare', 'tip', 'tolls', 'total']].corr()

plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Correlation Heatmap")
plt.show()
```

`.corr()` builds a matrix of correlations from -1 to +1. `annot=True` prints the value in each cell. Distance, fare and total are expected to be very strongly correlated.


### 4.4 Pair plot: distance, fare, tip and total

```python
sns.pairplot(df[['distance', 'fare', 'tip', 'total', 'pickup_borough']],
             hue='pickup_borough', corner=True)
plt.show()
```

A pair plot draws every pair of variables as a scatter plot, with each variable's distribution on the diagonal. The assignment asks to colour by pickup_zone, but that column has close to 200 different zones, which gives an unreadable legend and a very slow plot. Colouring by pickup_borough keeps the chart clear. To follow the assignment literally, limit the plot to the busiest zones:

```python
top_zones = df['pickup_zone'].value_counts().head(5).index
df_top = df[df['pickup_zone'].isin(top_zones)]

sns.pairplot(df_top[['distance', 'fare', 'tip', 'total', 'pickup_zone']],
             hue='pickup_zone', corner=True)
plt.show()
```


### 4.5 Violin plot: fare by payment method

```python
plt.figure(figsize=(8, 5))
sns.violinplot(data=df, x='payment', y='fare', hue='payment',
               palette='Set2', legend=False)
plt.title("Fare Distribution by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Fare ($)")
plt.show()
```

A violin plot combines a box plot with a smoothed distribution shape. Wider parts mean more trips at that fare.


## 5. Common Issue: Seaborn FutureWarning

Using `palette` without `hue` shows a red FutureWarning in newer Seaborn versions. It is a warning, not an error, and the chart still draws. The fix is to assign the x variable to `hue` and set `legend=False`, as done in the count plot and violin plot above.


## 6. Choosing the Right Chart

| Chart | Best used for |
|---|---|
| Line chart | Trends over time |
| Bar chart / Count plot | Comparing totals or counts across categories |
| Pie chart | Share of each category in the whole |
| Histogram | Distribution of one numeric variable |
| Box plot / Violin plot | Comparing distributions across categories, spotting outliers |
| Scatter plot | Relationship between two numeric variables |
| Heatmap | Correlation between many numeric variables |
| Pair plot | All pairwise relationships at once |


## 7. How to Run

- Open the notebook in Jupyter (`jupyter notebook`).
- Run all cells in order (**Kernel > Restart & Run All**), because the cleaning cells change `df` and every plot depends on them.
- Requirements: pandas, numpy, matplotlib, seaborn.

| File | Description |
|---|---|
| Python_DA_Assignment_2.ipynb | Jupyter notebook with all code and charts |
| README.md | Project documentation (this file) |

