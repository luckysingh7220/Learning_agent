# Linear Regression and Gradient Descent

## The Model
Linear regression predicts a continuous target y as a weighted sum of features: y_hat = w1*x1 + w2*x2 + ... + wn*xn + b. The weights w describe how much each feature contributes, and the bias b shifts the line up or down. With one feature, the model is a straight line y_hat = w*x + b, where w is the slope and b is the intercept.

## Cost Function: Mean Squared Error
To measure how wrong the model is, we use the mean squared error (MSE): MSE = (1/m) * sum((y_hat_i - y_i)^2) over m training examples. Squaring makes all errors positive and punishes large errors more heavily. Training means finding the weights and bias that minimise the MSE. Root mean squared error (RMSE) is the square root of MSE and is expressed in the same units as the target, which makes it easier to interpret.

## Gradient Descent
Gradient descent is an iterative optimisation algorithm. Starting from random weights, it repeatedly computes the gradient (the vector of partial derivatives) of the cost with respect to each parameter and takes a small step in the opposite direction, because the gradient points uphill. The update rule is w := w - alpha * dJ/dw, where alpha is the **learning rate**.

- If the learning rate is too small, training converges very slowly.
- If the learning rate is too large, the updates overshoot the minimum and the cost may diverge.
- Plotting the cost against iterations (a learning curve) is the simplest way to check convergence.

For MSE, the gradient with respect to w is (2/m) * sum((y_hat_i - y_i) * x_i), and with respect to b it is (2/m) * sum(y_hat_i - y_i).

### Variants
**Batch gradient descent** uses the whole dataset per step: stable but slow on large data. **Stochastic gradient descent (SGD)** uses one example per step: fast and noisy, which can help escape shallow local minima. **Mini-batch gradient descent** uses small batches (e.g. 32 examples) and is the standard in deep learning.

## The Normal Equation
For linear regression there is also a closed-form solution: w = (X^T X)^-1 X^T y. It needs no learning rate and no iterations, but inverting X^T X becomes expensive when there are many features, so gradient descent is preferred for large problems.

## Feature Scaling
When features have very different ranges (age 0-100 vs income 0-1,000,000), the cost surface becomes a long narrow valley and gradient descent zig-zags. Standardising features to mean 0 and standard deviation 1 makes the surface rounder and convergence much faster.

## Assumptions and Evaluation
Linear regression assumes a roughly linear relationship, independent errors, and constant error variance. The coefficient of determination R^2 measures the fraction of variance in y explained by the model: 1 is perfect, 0 means no better than predicting the mean. Residual plots (errors vs predictions) reveal non-linearity: a curved pattern suggests adding polynomial features.

## Worked Example
Suppose house prices (in lakhs) are 50, 70 and 90 for areas of 1000, 1500 and 2000 square feet. The points lie on a line with slope 0.04 lakh per square foot and intercept 10, so y_hat = 0.04*x + 10. A 1750 square-foot house is predicted at 0.04*1750 + 10 = 80 lakhs.
