# Logistic Regression (Classification Technique)

## Overview

Logistic Regression is a **supervised machine learning algorithm used for classification problems**.
It predicts the **probability that an input belongs to a particular class**.

Example applications:

* Spam vs Not Spam detection
* Disease prediction
* Fraud detection
* Customer churn prediction

The output is always a **probability between 0 and 1**.

---

## Why Not Linear Regression?

Linear Regression predicts **continuous values**.

```
y = β0 + β1x
```

Problem: Predictions can be **less than 0 or greater than 1**, which is not valid for probabilities.

Logistic Regression solves this using the **Sigmoid Function**.

---

## Sigmoid Function

The sigmoid function converts any value into a probability between **0 and 1**.

```
σ(z) = 1 / (1 + e^-z)

where
z = β0 + β1x
```

This produces an **S-shaped curve**.

---

## Decision Boundary

The predicted probability is converted into a class using a threshold.

```
If P ≥ 0.5 → Class = 1
If P < 0.5 → Class = 0
```

---

## Cost Function

Linear Regression uses **Mean Squared Error (MSE)**.

```
MSE = (1/n) Σ (y - ŷ)^2
```

But using MSE with the sigmoid function creates **optimization problems**.

Logistic Regression instead uses **Log Loss (Binary Cross Entropy)**.

```
Loss = -[ y log(p) + (1 - y) log(1 - p) ]
```

This heavily penalizes **confident wrong predictions**.

---

## Model Training

Parameters are learned using **Gradient Descent**, which minimizes the loss function.

Steps:

1. Initialize parameters
2. Compute predictions
3. Calculate loss
4. Update parameters
5. Repeat until convergence

---

## Evaluation Metrics

Logistic regression is evaluated using classification metrics.

**Confusion Matrix Components**

* True Positive (TP)
* True Negative (TN)
* False Positive (FP)
* False Negative (FN)

Common metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

---

## Advantages

* Simple and interpretable
* Fast training
* Works well for binary classification
* Provides probability outputs

---

## Limitations

* Cannot capture complex nonlinear patterns
* Sensitive to outliers
* Requires proper feature engineering

---

## Common Interview Questions

**1. What is logistic regression?**
A classification algorithm that predicts probabilities using the sigmoid function.

**2. Why can't we use linear regression for classification?**
Because linear regression outputs values outside the **0–1 range**, which is invalid for probabilities.

**3. What cost function is used in logistic regression?**
Log Loss (Binary Cross Entropy).

**4. What optimization method is used?**
Gradient Descent.

**5. What evaluation metrics are used?**
Accuracy, Precision, Recall, F1 Score, ROC-AUC.

---

## Python Implementation

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
```

---
