# Model Evaluation, Overfitting and Regularisation

## Generalisation
The goal of machine learning is to perform well on new, unseen data, not just on the training data. The gap between training performance and validation performance tells us how well a model generalises.

## Underfitting and Overfitting
**Underfitting** happens when the model is too simple to capture the pattern: both training and validation error are high. Example: fitting a straight line to clearly curved data. **Overfitting** happens when the model memorises noise in the training data: training error is very low but validation error is high. Example: a degree-15 polynomial passing through every training point.

## The Bias-Variance Trade-off
Expected error can be decomposed into bias squared, variance and irreducible noise. **Bias** is error from wrong assumptions (too simple a model). **Variance** is error from sensitivity to the particular training sample (too complex a model). Increasing model complexity lowers bias but raises variance; the best model balances the two.

## Learning Curves
Plotting training and validation error against training set size diagnoses the problem. If both curves are high and close together, the model has high bias: add features or use a more complex model. If there is a large gap between them, the model has high variance: get more data, simplify the model, or regularise.

## Cross-Validation
In **k-fold cross-validation** the training data is split into k folds (commonly 5 or 10). The model is trained k times, each time holding out a different fold for validation, and the k scores are averaged. This gives a more reliable estimate than a single split, especially on small datasets. **Stratified** k-fold keeps the class proportions equal in every fold, which matters for imbalanced classification.

## Regularisation
Regularisation adds a penalty on large weights to the cost function, discouraging overly complex models.

- **L2 (Ridge)** adds lambda * sum(w^2). It shrinks all weights smoothly towards zero.
- **L1 (Lasso)** adds lambda * sum(|w|). It can drive some weights exactly to zero, performing feature selection.
- **Elastic Net** combines L1 and L2.

The regularisation strength lambda is a hyperparameter: too large causes underfitting, too small leaves overfitting. In neural networks, **dropout** (randomly switching off neurons during training) and **early stopping** (stopping when validation error starts rising) are also regularisers.

## Hyperparameter Tuning
**Grid search** tries every combination from a predefined grid. **Random search** samples combinations randomly and is often more efficient when only a few hyperparameters matter. Both should be evaluated with cross-validation, never on the test set.

## Common Mistakes
- Tuning hyperparameters on the test set, which makes the reported score optimistic.
- Applying preprocessing (scaling, imputation) before splitting, which leaks information. Use pipelines so preprocessing is fitted only on training folds.
- Ignoring class imbalance; use stratified splits and suitable metrics such as F1 or recall.
