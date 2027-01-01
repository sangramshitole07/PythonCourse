# Optimizers in Deep Learning

**Reference:** Krish Naik – Deep Learning Lectures 359–365

**Topics Covered:**
1. Gradient Descent
2. Stochastic Gradient Descent (SGD)
3. Mini-Batch SGD
4. SGD with Momentum
5. Adagrad
6. RMSProp and Adadelta
7. Adam Optimizer

---

# 1. What is an Optimizer?

Before understanding different optimizers, let's understand why we need them.

Consider that we have built a neural network that predicts house prices.

We provide input features:

- Area of the house
- Number of bedrooms
- Location
- Age of the property

The neural network performs forward propagation and produces a prediction.

For example:

Actual price = ₹50 lakh

Predicted price = ₹40 lakh

There is an error of ₹10 lakh.

We calculate this error using a loss function.

But calculating the loss is not enough. We need to reduce it.

**This is where an optimizer comes into the picture.**

An optimizer is an algorithm that updates the weights and biases of a neural network to minimize the loss function.

### How does an optimizer work?

The general training process:

1. Forward propagation: Generate predictions.
2. Loss calculation: Calculate prediction error.
3. Backpropagation: Calculate gradients of the loss with respect to weights.
4. Optimizer: Use these gradients to update weights and biases.
5. Repeat the process until the model learns useful patterns.

### General Weight Update Formula

\[
W_{new}=W_{old}-\eta\frac{\partial L}{\partial W}
\]

Where:

- W = Weight.
- η = Learning rate.
- L = Loss function.
- ∂L/∂W = Gradient of loss with respect to weight.

Similarly, bias is updated:

\[
b_{new}=b_{old}-\eta\frac{\partial L}{\partial b}
\]

### What is Learning Rate?

Learning rate controls the size of each weight update.

Think of it as the step size taken while moving towards the minimum of the loss function.

- High learning rate: Large updates, but training may overshoot the minimum.
- Low learning rate: Small updates, but training may become slow.
- Appropriate learning rate: Helps achieve stable and efficient convergence.

**Important:** An optimizer does not directly guarantee that the model reaches the global minimum. Depending on the loss landscape and optimization settings, it may converge to a local minimum, a saddle point, or another stationary region.

---

# 2. Understanding Epoch, Iteration and Batch

These three terms are extremely important for understanding optimizers.

## 2.1 Epoch

An epoch means one complete pass through the entire training dataset.

Example:

Suppose our dataset contains 1,000 records.

If the model processes all 1,000 records once, one epoch is completed.

If we train the model for 10 epochs, the model processes the entire training dataset 10 times.

## 2.2 Batch

A batch is a group of training examples processed together during one training step.

Example:

Total dataset = 1,000 records.

Batch size = 100.

Each batch contains 100 records.

## 2.3 Iteration

An iteration is one optimizer update using one batch of training data.

For a dataset containing 1,000 records:

\[
Iterations\ per\ epoch=\frac{1000}{Batch\ Size}
\]

If batch size = 100:

\[
Iterations=\frac{1000}{100}=10
\]

Therefore:

- 1 epoch = 10 iterations.
- 10 epochs = 100 iterations.

### Quick Comparison

| Term | Meaning |
|---|---|
| Epoch | One complete pass through the dataset |
| Batch | A group of training examples |
| Batch Size | Number of examples in one batch |
| Iteration | One optimizer update |

**Important:** The number of iterations per epoch is generally the ceiling of dataset size divided by batch size when the final incomplete batch is retained.

---

# 3. Gradient Descent (Batch Gradient Descent)

## 3.1 What is Gradient Descent?

Gradient Descent is an optimization algorithm that minimizes the loss function by updating model weights using gradients calculated over the entire training dataset.

In simple words:

It looks at all the training examples, calculates the overall error, and updates the weights.

### Example

Suppose our dataset contains 1,000 records.

In Gradient Descent:

1. All 1,000 records are passed through the neural network.
2. Forward propagation calculates predictions.
3. The overall cost is calculated.
4. Backpropagation calculates gradients.
5. The optimizer updates the weights once.

This completes one iteration and one epoch.

### Weight Update Formula

\[
W_{new}=W_{old}-\eta\frac{\partial J(W)}{\partial W}
\]

Here, J(W) represents the cost calculated over the complete training dataset.

## 3.2 How Does It Work?

Imagine a mountain-shaped loss curve.

Our objective is to reach the lowest point of the curve.

This lowest point is called the global minimum.

Gradient Descent calculates the direction in which the loss decreases and updates the weights accordingly.

The process continues until the loss stops improving significantly or another stopping condition is reached.

## 3.3 Advantages

1. Uses the complete dataset to calculate gradients.
2. Gradient estimates are generally stable for a fixed dataset.
3. Can provide smooth convergence for suitable learning rates.
4. Straightforward mathematical implementation.

## 3.4 Disadvantages

1. Requires processing the entire dataset for every update.
2. High memory and computational requirements.
3. Slow updates for very large datasets.
4. Not practical for datasets that cannot fit into available memory when processed as one batch.

### When Should We Use It?

- Small datasets.
- Situations where stable full-dataset gradient estimates are useful.
- Simple optimization experiments
