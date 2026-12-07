# Backpropagation and Weight Updation

## 1. Introduction: Why Do We Need Backpropagation?

In the previous lecture, we understood that an Artificial Neural Network learns by adjusting its weights and biases to minimize prediction error.

But an important question remains:

**How does a neural network know which weights should be changed and by how much?**

Consider a neural network that predicts whether a student will pass or fail based on:

- IQ.
- Study hours.
- Play hours.

Suppose the actual output is 1 (Pass), but the network predicts 0.3.

The network has made an incorrect prediction.

Now, consider the following questions:

- Which weight contributed to this incorrect prediction?
- Should that weight increase or decrease?
- How much should it change?
- How do we update weights in earlier hidden layers?

Backpropagation helps answer these questions.

### Definition

Backpropagation is an algorithm used to calculate the gradients of a loss function with respect to the weights and biases of a neural network by applying the chain rule of differentiation.

These gradients are subsequently used by an optimizer to update the model parameters and minimize the loss.

**Important distinction:**

- Backpropagation calculates gradients.
- The optimizer uses gradients to update weights and biases.
- Gradient Descent is one type of optimization algorithm.

They are related but are not the same thing.

---

## 2. Understanding the Neural Network Architecture

Let's consider the same architecture used in the lecture.

We have:

- 3 input features.
- 2 neurons in the hidden layer.
- 1 output neuron.

Input features:

- x₁ = IQ
- x₂ = Study Hours
- x₃ = Play Hours

Architecture:

Input Layer (3) → Hidden Layer (2) → Output Layer (1)

The network is fully connected, meaning every neuron in one layer connects to every neuron in the next layer.

### Weight initialization

From input to hidden layer:

- w₁: x₁ to hidden neuron 1
- w₂: x₁ to hidden neuron 2
- w₃: x₂ to hidden neuron 1
- w₄: x₂ to hidden neuron 2
- w₅: x₃ to hidden neuron 1
- w₆: x₃ to hidden neuron 2

From hidden layer to output layer:

- w₇: Hidden neuron 1 to output neuron
- w₈: Hidden neuron 2 to output neuron

There are also three biases:

- b₁ for hidden neuron 1.
- b₂ for hidden neuron 2.
- b₃ for the output neuron.

Therefore:

Total weights = 8

Total biases = 3

Total trainable parameters = 11

The weights are initialized before training using an appropriate initialization method.

The biases are also initialized.

---

## 3. Understanding Forward Propagation

Before understanding backpropagation, we must understand how the network generates predictions.

Forward propagation is the process of passing input data through the neural network to calculate the predicted output.

### Step 1: Input to Hidden Layer

The first hidden neuron receives all three input features.

Its weighted sum is:

z₁ = x₁w₁ + x₂w₃ + x₃w₅ + b₁

The second hidden neuron receives:

z₂ = x₁w₂ + x₂w₄ + x₃w₆ + b₂

Now apply the activation function:

h₁ = f(z₁)

h₂ = f(z₂)

Here:

- h₁ = Output of hidden neuron 1.
- h₂ = Output of hidden neuron 2.
- f = Activation function.

### Step 2: Hidden Layer to Output Layer

The output neuron receives h₁ and h₂.

Weighted sum:

z₃ = h₁w₇ + h₂w₈ + b₃

Apply the output activation function:

ŷ = g(z₃)

Where:

- ŷ = Predicted output.
- g = Output activation function.

For binary classification, we commonly use the sigmoid activation function in the output layer.

It converts the output into a value between 0 and 1.

### Step 3: Calculate the Loss

Suppose:

Actual output (y) = 1

Predicted output (ŷ) = 0.3

The network has not made an accurate prediction.

We calculate the loss using an appropriate loss function.

For a simple illustrative squared-error loss:

L = (y - ŷ)²

L = (1 - 0.3)²

L = 0.49

Our objective is to reduce this loss by updating the weights and biases.

Note: For binary classification, Binary Cross-Entropy is generally preferred over squared error. We are using squared error here only to illustrate the loss concept.

---

## 4. What is Backpropagation?

Once the loss is calculated, we need to determine how each trainable parameter affects the loss.

This is where backpropagation comes into the picture.

Backpropagation calculates gradients by moving backward from the output layer towards the input layer.

The general flow is:

Input → Hidden Layer → Output → Loss

Then:

Loss → Output Layer → Hidden Layer

Why backward?

Because the loss is calculated at the output, and we need to determine how changes in earlier weights affect that final loss.

Backpropagation uses derivatives and the chain rule to calculate these dependencies.

### What is a gradient?

A gradient tells us how sensitive the loss is to changes in a particular parameter.

For a weight w:

∂L/∂w

This represents the rate of change of loss with respect to that weight.

Interpretation:

- Positive gradient: Increasing the weight slightly increases the loss locally.
- Negative gradient: Increasing the weight slightly decreases the loss locally.
- Zero gradient: The loss has zero local first-order sensitivity to that parameter.

The gradient gives us the direction in which the parameter should be adjusted to reduce the loss.

---

# PART 2: Weight Updation and Gradient Descent

## 5. Weight Updation Formula

This is the most important formula from the lecture.

The general weight updation formula is:

w(new) = w(old) - η × ∂L/∂w(old)

Or:

w_new = w_old - η(∂L/∂w)

Where:

- w_new = Updated weight.
- w_old = Previous weight.
- η = Learning rate.
- L = Loss function.
- ∂L/∂w = Gradient of loss with respect to weight.

Similarly, the bias is updated using:

b_new = b_old - η(∂L/∂b)

### Why do we subtract the gradient?

This is a very important conceptual question.

Our objective is to minimize the loss function.

The gradient indicates the direction of steepest local increase in the loss.

Therefore, moving in the opposite direction of the gradient generally decreases the loss locally.

That is why we subtract the gradient.

If we added the gradient, we would generally move towards increasing the loss rather than decreasing it.

---

## 6. Understanding Gradient Descent Graphically

Imagine plotting:

- X-axis: Weight value.
- Y-axis: Loss value.

The resulting loss curve represents how the loss changes as a particular weight changes, while other parameters are held fixed.

Our objective is to find a weight value that produces a low loss.

Consider a bowl-shaped loss curve:

At the left side:

The slope is negative.

At the bottom:

The slope is zero.

At the right side:

The slope is positive.

This gives us two important situations.

### Case 1: Negative Gradient

Suppose:

w_old = 2

Learning rate = 0.1

Gradient = -4

Using:

w_new = w_old - η(gradient)

w_new = 2 - 0.1(-4)

w_new = 2 + 0.4

w_new = 2.4

The weight increases.

Why?

Because the gradient is negative, subtracting it increases the weight.

This moves the weight towards the minimum in the illustrated left-side situation.

### Case 2: Positive Gradient

Suppose:

w_old = 8

Learning rate = 0.1

Gradient
