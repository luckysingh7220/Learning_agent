# Machine Learning Foundations

## What is Machine Learning?
Machine learning (ML) is the study of algorithms that improve their performance on a task by learning from data instead of being explicitly programmed with rules. Tom Mitchell's classic definition: a program learns from experience E with respect to a task T and performance measure P if its performance on T, as measured by P, improves with experience E. For example, a spam filter (task T: classify emails) learns from labelled emails (experience E) and is judged by its accuracy (measure P).

## Types of Machine Learning
**Supervised learning** uses labelled examples, pairs of inputs (features) and outputs (labels or targets). The model learns a mapping from features to labels. Regression predicts continuous values (house price), while classification predicts discrete classes (spam or not spam).

**Unsupervised learning** works with unlabelled data and discovers structure on its own. Clustering (k-means) groups similar points, and dimensionality reduction (PCA) compresses many features into a few informative ones.

**Reinforcement learning** trains an agent that interacts with an environment, receives rewards, and learns a policy that maximises long-term reward. Game-playing agents and robot control are typical examples.

## Features, Labels and Datasets
A dataset is usually a table: each row is an example and each column is a feature. The label is the column we want to predict. Good features carry signal about the label; irrelevant or noisy features make learning harder. Feature engineering, creating informative features from raw data, often matters more than the choice of algorithm.

## Training, Validation and Test Sets
To estimate how a model will behave on unseen data, the data is split into three parts. The **training set** is used to fit model parameters. The **validation set** is used to tune hyperparameters and select models. The **test set** is touched only once, at the end, to report an unbiased estimate of performance. A common split is 70/15/15. Using test data during development leads to *data leakage* and over-optimistic results.

## The Machine Learning Workflow
1. Define the problem and the success metric.
2. Collect and clean data: handle missing values, remove duplicates, fix wrong types.
3. Explore the data with summary statistics and plots.
4. Engineer and scale features (standardisation subtracts the mean and divides by the standard deviation).
5. Train a baseline model, then iterate on better models.
6. Evaluate on validation data, tune hyperparameters.
7. Test once, deploy, and monitor for data drift.

## Parameters vs Hyperparameters
Parameters are learned from data, such as the weights of a linear model. Hyperparameters are set before training and control the learning process, such as the learning rate, the number of trees in a forest, or the regularisation strength. Hyperparameters are chosen using the validation set or cross-validation.

## Common Beginner Mistakes
- Evaluating on the training data and believing the model is excellent.
- Forgetting to scale features for distance-based or gradient-based models.
- Leaking information from the test set, e.g. fitting a scaler on the full dataset before splitting.
- Choosing accuracy as the metric for a heavily imbalanced dataset.
