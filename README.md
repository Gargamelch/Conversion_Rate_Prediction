# Conversion Rate Prediction

[![GitHub](https://img.shields.io/badge/GitHub-Conversion__Rate__Prediction-181717?style=flat&logo=github)](https://github.com/Gargamelch/Conversion_Rate_Prediction)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3130/)

A machine learning project that predicts if a website visitor will subscribe to the newsletter (converted). We use simple data about visitor behavior and demographics to find ways to improve sign-ups in the future.

This project uses labeled training data to build and test a model. Then we make predictions on unlabeled test data to check accuracy (using F1-score).

## Data source

- **Train** (labelled): [conversion_data_train.csv](https://julie-resources.s3.eu-west-3.amazonaws.com/analysis-fullstack-fulltime-v2/machine-learning-projects-dafs/conversion-rate-prediction-dafs/conversion_data_train.csv)
- **Test** (unlabelled): [conversion_data_test.csv](https://julie-resources.s3.eu-west-3.amazonaws.com/analysis-fullstack-fulltime-v2/machine-learning-projects-dafs/conversion-rate-prediction-dafs/conversion_data_test.csv)


## Dataset

`conversion_data_train.csv` - 284,580 rows, 6 columns:

| Column | Description |
|---|---|
| `country` | Visitor's country (China, Germany, UK, US) |
| `age` | Visitor's age |
| `new_user` | 1 = first-time visitor, 0 = returning visitor |
| `source` | Traffic source (Ads, Direct, Seo) |
| `total_pages_visited` | Number of pages visited during the session |
| `converted` | Target: 1 = signed up, 0 = did not sign up |

`conversion_data_test.csv` has the same columns except `converted`, which we need to predict.

The dataset is highly imbalanced: only **~3.2%** of visitors convert.

## Project structure

```
.
├── Conversion_rate_challenge.ipynb   # Main notebook (EDA, preprocessing, modeling, evaluation, recommendations)
├── conversion_data_train.csv         # Labelled training data
├── conversion_data_test.csv          # Unlabelled test data
└── README.md
```

## Approach

1. **Exploratory Data Analysis**: Distribution of each feature, conversion rate by country/source/user type, outlier detection (two visitors with age > 100), and a check on the dataset's high duplicate-row rate (~94%), which is expected and not a data quality issue.
2. **Preprocessing**: Use of `scikit-learn` for handling missing values, standard scaling numeric features, and one-hot encoding categorical features.
3. **Modeling**: A one-feature logistic regression baseline, followed by a full-feature logistic regression, Ridge, Lasso, Random Forest, and XGBoost, each tuned via `GridSearchCV` on F1-score. Feature engineering (log-transformed page views, interaction terms) was tested on top of Logistic Regression, Ridge, Lasso, Random Forest, and XGBoost as well, for **11 models in total**.
4. **Final model & interpretation**: The best-performing model's coefficients were analyzed to find business recommendations.
5. **Submission**: Retrain on all available data and predict on the test file for submission.

## Results

Held-out test F1-score, sorted highest to lowest:

| Model | Test F1-score |
|---|---|
| **Logistic Regression (full features)** ⭐ | **0.7639** |
| Lasso (feature-engineered) | 0.7628 |
| Ridge | 0.7628 |
| Logistic Regression (feature-engineered) | 0.7620 |
| Lasso | 0.7606 |
| XGBoost | 0.7601 |
| Ridge (feature-engineered) | 0.7600 |
| Random Forest | 0.7599 |
| Random Forest (feature-engineered) | 0.7589 |
| XGBoost (feature-engineered) | 0.7562 |
| Baseline (1 feature: `total_pages_visited`) | 0.7060 |

All tuned models converge to essentially the same F1-score (within ~0.006 of each other) once evaluated on a consistent, stratified split, and feature engineering did not meaningfully improve any of them. **Logistic Regression (full features) was selected as the final model** for its comparable performance and because it's easier to interpret. On the held-out test set it reaches 85% precision and 69% recall.

## Key findings

- **`total_pages_visited` is by far the strongest predictor** of conversion, alone explaining roughly 92% of the full model's F1-score.
- **China converts way less** than Germany, UK, or US, even after accounting for other factors. This suggests a localisation problem, not lack of interest.
- **New (first-time) visitors convert less** than returning ones.
- **Older visitors convert somewhat less** than younger ones.
- **Traffic source has a comparatively small effect**: direct traffic performed a bit worse than Ads and SEO.

## Recommendations

- Investigate the conversion gap for Chinese visitors: look into possible issues like language barriers, registration problems, or regional signup blocks instead of assuming Chinese users are less interested.
- Help new users: make onboarding simpler with visual guides and faster access to newsletter samples.
- Track engagement in real-time: use how many pages someone visits as a signal to show the signup prompt when they seem most interested.
- Consider whether marketing and content strategy should skew toward a younger audience, since older visitors convert less.
- Deprioritize direct-traffic optimization: the gap versus Ads/SEO is real but small, so it isn't worth immediate resourcing.

## Validating before rollout

These findings are correlations, not proven causes. Before rolling any of them out broadly:
- A/B test the page-depth signup prompt and the new onboarding flow to confirm they actually raise conversion.
- Track conversion by country after any localization fix, to confirm the China gap closes as expected.
