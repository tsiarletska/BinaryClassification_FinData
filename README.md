# Binary Classification on Anonymized Financial Data

## Overview
This project involves an end-to-end machine learning pipeline designed to predict a binary target variable (`Y`) based on a dataset of anonymized features (`X1` - `X17`). 

The analysis focuses heavily on **rigorous data cleaning**, **statistical hypothesis testing**, and **handling class imbalance** in a mixed-currency dataset (EUR and SEK).

## 🛠 Tech Stack
- **Language:** Python 3.x
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Statistical Analysis:** SciPy (Mann-Whitney U, Winsorization)
- **Machine Learning:** Scikit-Learn (Random Forest, Logistic Regression, K-Means, PowerTransformer)

## Key Challenges & Solutions

The dataset presented several "real-world" data quality issues that required custom engineering:

### 1. Mixed Currencies
The `X16_income` feature contained values in both **EUR** and **SEK**. 
- **Solution:** Normalized all income values to EUR using the `currency_converter` library to create a consistent `X16_EUR_income` feature.

### 2. Extreme Negative Values (Dirty Data)
Features `X2`, `X7`, and `X10` contained specific negative placeholders (e.g., `-999`, `-99`) comprising ~30% of the data.
- **Solution for X2:** Identified moderate correlation with `X3` and `X12`. Used **K-Means Clustering** to impute these negative values with the cluster mean of positive values.
- **Solution for X7/X10:** Applied **Winsorization** to cap extreme outliers at the minimum positive value, preserving the data distribution without dropping valuable rows.

### 3. Non-Normal Distributions
Logistic Regression requires normally distributed features.
- **Solution:** Applied **Yeo-Johnson Power Transformation** to handle skewed data and negative values.

## Statistical Analysis

Before modeling, I validated feature relevance using the **Mann-Whitney U Test**.
- **Hypothesis:** Are the distributions of features different for Class 0 vs. Class 1?
- **Result:** All numerical features showed a statistically significant difference (p < 0.05) between the two classes, confirming their potential predictive power.

## Model Performance

Two models were trained and evaluated:

### 1. Random Forest Classifier (RFC)
Selected for its robustness to outliers and non-linear data.
- **Performance:** Accuracy ~63%
- **Optimization:** Experimented with `class_weights` to handle the slight imbalance (55% vs 45%).

### 2. Logistic Regression
Selected as a baseline linear model.
- **Performance:** Comparable to RFC after extensive feature scaling and transformation.
- **Observation:** Despite normalization efforts, the complex nature of the anonymized features limited the linear model's effectiveness.

## Future Improvements
If more data or domain context were available, I would:
1.  **Refine Feature Engineering:** Investigate the specific meaning of `X2` to improve the K-Means imputation logic.
2.  **Ensemble Methods:** Attempt stacking the RFC with a Gradient Boosting model (XGBoost/LightGBM) to capture more subtle patterns.
3.  **Dimensionality Reduction:** Explore PCA to reduce noise from weaker features.

## Project Structure
- `classification.ipynb`: The complete analysis, including EDA, cleaning, and modeling steps.
- `dataset.csv`: (Excluded for privacy) Contains the raw dataset.