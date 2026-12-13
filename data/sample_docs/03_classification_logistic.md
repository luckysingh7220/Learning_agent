# Classification and Logistic Regression

## Classification Problems
In classification the target is a category. Binary classification has two classes (fraud / not fraud); multi-class classification has more (digit 0-9). Instead of predicting a number directly, classifiers usually predict the probability of each class and then apply a decision threshold.

## Logistic Regression
Logistic regression computes a linear score z = w.x + b and passes it through the **sigmoid** function sigma(z) = 1 / (1 + e^-z), which squashes any real number into the range 0 to 1. The output is interpreted as P(y = 1 | x). With the default threshold of 0.5, the model predicts class 1 when z > 0. The set of points where z = 0 is the **decision boundary**, which is a straight line (or hyperplane) for logistic regression.

## Log Loss (Binary Cross-Entropy)
MSE is a poor cost for classification because combined with the sigmoid it produces a non-convex surface. Logistic regression instead minimises log loss: J = -(1/m) * sum(y*log(p) + (1-y)*log(1-p)). Confident wrong predictions are punished very heavily. The cost is convex, so gradient descent finds the global minimum.

## Multi-class Classification
Softmax regression generalises logistic regression to K classes. It produces one score per class and converts them to probabilities that sum to 1 using the softmax function. One-vs-rest is an alternative that trains one binary classifier per class.

## Evaluation Metrics for Classification
A **confusion matrix** counts true positives (TP), false positives (FP), true negatives (TN) and false negatives (FN).

- **Accuracy** = (TP + TN) / total. Misleading for imbalanced data: a model that always predicts "not fraud" is 99% accurate if only 1% of transactions are fraud.
- **Precision** = TP / (TP + FP): of the items predicted positive, how many really are positive. Important when false alarms are costly (spam filtering).
- **Recall** = TP / (TP + FN): of the real positives, how many we found. Important when misses are costly (disease screening).
- **F1 score** is the harmonic mean of precision and recall and balances the two.
- **ROC-AUC** measures how well the model ranks positives above negatives across all thresholds; 0.5 is random and 1.0 is perfect.

Changing the threshold trades precision against recall: a lower threshold increases recall and decreases precision.

## Other Classifiers
**k-Nearest Neighbours** classifies a point by majority vote among its k closest training points; it requires feature scaling. **Decision trees** split the data on feature thresholds that maximise purity (Gini impurity or entropy) and are easy to interpret but overfit easily. **Random forests** average many trees trained on bootstrap samples with random feature subsets, which reduces variance.

## Worked Example
A model screens 100 patients, 10 of whom have the disease. It flags 12 patients, 8 of whom are truly sick. TP = 8, FP = 4, FN = 2, TN = 86. Precision = 8/12 = 0.67, recall = 8/10 = 0.80, accuracy = 94/100 = 0.94.
