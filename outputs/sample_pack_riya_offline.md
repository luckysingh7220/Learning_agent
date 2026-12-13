# Personalised Machine Learning plan for Riya

A 4-week, beginner-level plan focused on: gradient descent, linear regression, classification metrics, overfitting.

**Learner:** Riya | **Level:** beginner | **Style:** examples | **Plan:** 4 weeks x 6 h

## Skill gaps

- **gradient descent** - mastery 25/100, priority high
- **classification metrics** - mastery 30/100, priority high
- **linear regression** - mastery 40/100, priority medium
- **overfitting** - mastery 45/100, priority medium

_Strategy:_ Start with the lowest-mastery topics and teach each idea through worked numerical examples. Re-assess after every module.

## Week 1: Gradient Descent

*Difficulty:* beginner | *Hours:* 6.0 | *Sources:* S4, S5, S6

**Objectives**

- Explain gradient descent
- Identify gradient descent
- Compute a simple example of gradient descent

**Activities**

- Read the explanation and cited notes
- Work through the worked example by hand, then a variation of it
- Complete the assignment and the quiz

### Explanation

**Batch gradient descent** uses the whole dataset per step: stable but slow on large data. **Stochastic gradient descent (SGD)** uses one example per step: fast and noisy, which can help escape shallow local minima. **Mini-batch gradient descent** uses small batches (e.g. Gradient descent is an iterative optimisation algorithm. It needs no learning rate and no iterations, but inverting X^T X becomes expensive when there are many features, so gradient descent is preferred for large problems. [S4] [S5]

**Worked example:** **Stochastic gradient descent (SGD)** uses one example per step: fast and noisy, which can help escape shallow local minima.

**Key points**

- When features have very different ranges (age 0-100 vs income 0-1,000,000), the cost surface becomes a long narrow valley and gradient descent zig-zags.
- Starting from random weights, it repeatedly computes the gradient (the vector of partial derivatives) of the cost with respect to each parameter and takes a small step in the opposite direction, because the gradient points uphill.
- For MSE, the gradient with respect to w is (2/m) * sum((y_hat_i - y_i) * x_i), and with respect to b it is (2/m) * sum(y_hat_i - y_i).
- 32 examples) and is the standard in deep learning.

**Common mistakes**

- - If the learning rate is too large, the updates overshoot the minimum and the cost may diverge.

### Assignment: Gradient Descent in practice (conceptual, beginner)

Using the cited course notes, explain gradient descent and then compute a simple example of gradient descent. Support your answer with one example of your own and explain each step.

**Deliverables**

- Written answer or notebook
- One original worked example
- Short reflection on what was hardest

| Criterion | Marks |
|---|---|
| Conceptual correctness | 4 |
| Worked example / implementation | 4 |
| Clarity and reflection | 2 |

**Hints:** Re-read source S4

## Week 2: Linear Regression

*Difficulty:* beginner | *Hours:* 6.0 | *Sources:* S7, S8, S9

**Objectives**

- Explain linear regression
- Identify linear regression
- Compute a simple example of linear regression

**Activities**

- Read the explanation and cited notes
- Work through the worked example by hand, then a variation of it
- Complete the assignment and the quiz

### Explanation

Linear regression predicts a continuous target y as a weighted sum of features: y_hat = w1*x1 + w2*x2 + ... Logistic regression computes a linear score z = w.x + b and passes it through the **sigmoid** function sigma(z) = 1 / (1 + e^-z), which squashes any real number into the range 0 to 1. Linear regression assumes a roughly linear relationship, independent errors, and constant error variance. The set of points where z = 0 is the **decision boundary**, which is a straight line (or hyperplane) for logistic regression. The weights w describe how much each feature contributes, and the bias b shifts the line up or down. [S7] [S8]

**Worked example:** Linear regression predicts a continuous target y as a weighted sum of features: y_hat = w1*x1 + w2*x2 + ...

**Key points**

- With one feature, the model is a straight line y_hat = w*x + b, where w is the slope and b is the intercept.
- The output is interpreted as P(y = 1 | x).
- With the default threshold of 0.5, the model predicts class 1 when z > 0.
- The coefficient of determination R^2 measures the fraction of variance in y explained by the model: 1 is perfect, 0 means no better than predicting the mean.

### Assignment: Linear Regression in practice (conceptual, beginner)

Using the cited course notes, explain linear regression and then compute a simple example of linear regression. Support your answer with one example of your own and explain each step.

**Deliverables**

- Written answer or notebook
- One original worked example
- Short reflection on what was hardest

| Criterion | Marks |
|---|---|
| Conceptual correctness | 4 |
| Worked example / implementation | 4 |
| Clarity and reflection | 2 |

**Hints:** Re-read source S7

## Week 3: Classification Metrics

*Difficulty:* beginner | *Hours:* 6.0 | *Sources:* S1, S2, S3

**Objectives**

- Explain classification metrics
- Identify classification metrics
- Compute a simple example of classification metrics

**Activities**

- Read the explanation and cited notes
- Work through the worked example by hand, then a variation of it
- Complete the assignment and the quiz

### Explanation

In classification the target is a category. Binary classification has two classes (fraud / not fraud); multi-class classification has more (digit 0-9). MSE is a poor cost for classification because combined with the sigmoid it produces a non-convex surface. A **confusion matrix** counts true positives (TP), false positives (FP), true negatives (TN) and false negatives (FN). Instead of predicting a number directly, classifiers usually predict the probability of each class and then apply a decision threshold. [S1] [S2]

**Worked example:** Logistic regression instead minimises log loss: J = -(1/m) * sum(y*log(p) + (1-y)*log(1-p)).

**Key points**

- Logistic regression instead minimises log loss: J = -(1/m) * sum(y*log(p) + (1-y)*log(1-p)).
- Confident wrong predictions are punished very heavily.
- The cost is convex, so gradient descent finds the global minimum.
- Softmax regression generalises logistic regression to K classes.

### Assignment: Classification Metrics in practice (conceptual, beginner)

Using the cited course notes, explain classification metrics and then compute a simple example of classification metrics. Support your answer with one example of your own and explain each step.

**Deliverables**

- Written answer or notebook
- One original worked example
- Short reflection on what was hardest

| Criterion | Marks |
|---|---|
| Conceptual correctness | 4 |
| Worked example / implementation | 4 |
| Clarity and reflection | 2 |

**Hints:** Re-read source S1

## Week 4: Overfitting

*Difficulty:* beginner | *Hours:* 6.0 | *Sources:* S10, S11, S12

**Objectives**

- Explain overfitting
- Identify overfitting
- Compute a simple example of overfitting

**Activities**

- Read the explanation and cited notes
- Work through the worked example by hand, then a variation of it
- Complete the assignment and the quiz

### Explanation

**Overfitting** happens when the model memorises noise in the training data: training error is very low but validation error is high. - **Overfitting**: networks have many parameters. The regularisation strength lambda is a hyperparameter: too large causes underfitting, too small leaves overfitting. The goal of machine learning is to perform well on new, unseen data, not just on the training data. The gap between training performance and validation performance tells us how well a model generalises. [S10] [S11]

**Worked example:** Example: fitting a straight line to clearly curved data.

**Key points**

- **Underfitting** happens when the model is too simple to capture the pattern: both training and validation error are high.
- Example: fitting a straight line to clearly curved data.
- Example: a degree-15 polynomial passing through every training point.
- - **Vanishing and exploding gradients**: gradients become tiny or huge as they pass through many layers.

**Common mistakes**

- The regularisation strength lambda is a hyperparameter: too large causes underfitting, too small leaves overfitting.

### Assignment: Overfitting in practice (conceptual, beginner)

Using the cited course notes, explain overfitting and then compute a simple example of overfitting. Support your answer with one example of your own and explain each step.

**Deliverables**

- Written answer or notebook
- One original worked example
- Short reflection on what was hardest

| Criterion | Marks |
|---|---|
| Conceptual correctness | 4 |
| Worked example / implementation | 4 |
| Clarity and reflection | 2 |

**Hints:** Re-read source S10

## Assessment

**Q1. Fill in the blank: _____ uses the whole dataset per step: stable but slow on large data.** _(gradient descent, remember)_

A. sigmoid
B. Learning rate choice
C. early stopping
D. Batch gradient descent

<details><summary>Answer</summary>D - The course notes define this as 'Batch gradient descent' [S4].</details>

**Q2. Fill in the blank: _____ uses one example per step: fast and noisy, which can help escape shallow local minima.** _(gradient descent, remember)_

A. early stopping
B. L1 (Lasso)
C. Stochastic gradient descent (SGD)
D. Underfitting

<details><summary>Answer</summary>C - The course notes define this as 'Stochastic gradient descent (SGD)' [S4].</details>

**Q3. Fill in the blank: Logistic regression computes a linear score z = w.x + b and passes it through the _____ function sigma(z) = 1 / (1 + e^-z), which squashes any real number into the range 0 to 1.** _(linear regression, remember)_

A. Mini-batch gradient descent
B. sigmoid
C. L2 (Ridge)
D. Batch gradient descent

<details><summary>Answer</summary>B - The course notes define this as 'sigmoid' [S8].</details>

**Q4. Fill in the blank: The set of points where z = 0 is the _____, which is a straight line (or hyperplane) for logistic regression.** _(linear regression, remember)_

A. decision boundary
B. confusion matrix
C. Elastic Net
D. learning rate

<details><summary>Answer</summary>A - The course notes define this as 'decision boundary' [S8].</details>

**Q5. Fill in the blank: A _____ counts true positives (TP), false positives (FP), true negatives (TN) and false negatives (FN).** _(classification metrics, remember)_

A. L1 (Lasso)
B. Overfitting
C. confusion matrix
D. sigmoid

<details><summary>Answer</summary>C - The course notes define this as 'confusion matrix' [S1].</details>

**Q6. Fill in the blank: _____ happens when the model is too simple to capture the pattern: both training and validation error are high.** _(overfitting, remember)_

A. Underfitting
B. early stopping
C. L1 (Lasso)
D. sigmoid

<details><summary>Answer</summary>A - The course notes define this as 'Underfitting' [S10].</details>

**Q7. Fill in the blank: _____ happens when the model memorises noise in the training data: training error is very low but validation error is high.** _(overfitting, remember)_

A. Overfitting
B. Stochastic gradient descent (SGD)
C. Elastic Net
D. Vanishing and exploding gradients

<details><summary>Answer</summary>A - The course notes define this as 'Overfitting' [S10].</details>

## Sources

- **[S1]** 03_classification_logistic.md (chunk 03_classification_logistic.md#15)
- **[S2]** 03_classification_logistic.md (chunk 03_classification_logistic.md#12)
- **[S3]** 03_classification_logistic.md (chunk 03_classification_logistic.md#14)
- **[S4]** 02_linear_regression.md (chunk 02_linear_regression.md#9)
- **[S5]** 02_linear_regression.md (chunk 02_linear_regression.md#8)
- **[S6]** 02_linear_regression.md (chunk 02_linear_regression.md#10)
- **[S7]** 02_linear_regression.md (chunk 02_linear_regression.md#6)
- **[S8]** 03_classification_logistic.md (chunk 03_classification_logistic.md#13)
- **[S9]** 02_linear_regression.md (chunk 02_linear_regression.md#11)
- **[S10]** 04_model_evaluation.md (chunk 04_model_evaluation.md#18)
- **[S11]** 05_neural_networks.md (chunk 05_neural_networks.md#26)
- **[S12]** 04_model_evaluation.md (chunk 04_model_evaluation.md#21)