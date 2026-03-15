# Credit Card Fraud Detection

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Detecting fraudulent credit card transactions on a severely imbalanced dataset — fraud accounts for just **0.17%** of all transactions. Five classification approaches compared, with a focus on handling class imbalance through undersampling and oversampling techniques.

**Dataset:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 transactions, 492 fraud cases.

---

## The Core Challenge

Standard accuracy is meaningless here. A model that predicts "not fraud" every single time would be 99.83% accurate — and completely useless. The real metric is **AUPRC** (Area Under the Precision-Recall Curve), which measures how well the model actually catches fraud without drowning the fraud team in false alarms.

---

## Approach

**1. Exploratory Data Analysis**
- Transaction amount distribution across fraud vs. normal classes
- Feature correlation analysis — V17, V14, V12, V10 negatively correlated with fraud; V2, V4, V11, V19 positively correlated
- Time-based fraud pattern analysis

**2. Handling Class Imbalance**
- Baseline (no resampling)
- Random Undersampling — balanced to 365 fraud / 365 normal
- SMOTE Oversampling — balanced to 213,220 per class

**3. Models Compared**
- Logistic Regression
- Decision Tree Classifier
- Random Forest
- Gradient Boosting
- Neural Network (4 hidden layers, Adam + RMSProp optimizers)

---

## Results

| Model | Sampling | AUPRC | F1 (Fraud) | Precision | Recall |
|---|---|---|---|---|---|
| Logistic Regression | None | 0.41 | — | — | — |
| Decision Tree | Oversampling | 0.34 | 0.56 | 0.43 | 0.79 |
| **Random Forest** | **Oversampling** | **0.70** | **0.84** | **0.89** | **0.79** |
| Gradient Boosting | Oversampling | 0.12 | 0.23 | 0.14 | 0.88 |
| Neural Network | Oversampling | 0.0015 | — | — | — |

**Winner: Random Forest with oversampling** — AUPRC of 0.70, catching 85 out of 108 fraud cases in the test set with only 10 false positives.

---

## Key Findings

**Random Forest outperformed Neural Networks significantly.** The neural network failed to learn anything meaningful (AUPRC: 0.0015, accuracy stuck at ~0.17% throughout training). Most likely cause: the oversampled dataset of 426,440 samples with highly imbalanced original signal overwhelmed the network's ability to converge. Random Forest's ensemble of decision trees handled the noisy, imbalanced signal far better.

**Oversampling beat undersampling for Random Forest.** Undersampling discarded too much data — only 730 training samples after balancing. Oversampling gave the model enough signal from both classes to learn meaningful boundaries.

**Feature importance:** V14, V4, V12, and V10 were the strongest predictors of fraud — consistent with the correlation analysis done during EDA.

---

## Tech Stack

- **Python** — pandas, numpy, scikit-learn, imbalanced-learn
- **Visualization** — matplotlib, seaborn, plotly
- **Models** — LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, GradientBoostingClassifier
- **Neural Network** — Keras (TensorFlow backend)
- **Resampling** — RandomUnderSampler, SMOTE

---

## Running the Notebook

```bash
git clone https://github.com/HanumatNarra/credit-card-fraud-detection.git
cd credit-card-fraud-detection

pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn plotly tensorflow

# Download dataset from Kaggle and place as creditcard.csv in the root
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

jupyter notebook Creditcard_fraud.ipynb
```

---

## License

MIT
