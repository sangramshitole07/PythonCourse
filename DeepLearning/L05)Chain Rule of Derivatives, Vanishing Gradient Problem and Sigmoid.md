# 345–346. Chain Rule of Derivatives, Vanishing Gradient Problem and Sigmoid

# PART 1: CHAIN RULE OF DERIVATIVES

## 1. What is the Chain Rule?

The Chain Rule is a mathematical technique used to calculate the derivative of a function that depends on another function.

In simple words:

**When one variable depends on another variable through intermediate variables, the chain rule helps calculate how a change in the first variable affects the final output.**

Why do we need it in Deep Learning?

In a neural network, an input weight does not directly produce the final loss. It affects a neuron, that neuron affects another neuron, and eventually the output affects the loss.

Therefore, we need the chain rule to calculate how each weight contributes to the final loss.

This is the mathematical foundation of backpropagation.

## 2. Basic Mathematical Understanding

Suppose:

y = f(u)

And:

u = g(x)

Then y depends on x through u.

The chain rule is:

dy/dx = (dy/du) × (du/dx)

In simple words:

Derivative of final output with respect to input = Product of derivatives through intermediate functions.

### Numerical example

Suppose:

y = u²

u = 3x + 2

We need to calculate dy/dx.

Step 1: Differentiate y with respect to u.

dy/du = 2u

Step 2: Differentiate u with respect to x.

du/dx = 3

Step 3: Apply chain rule.

dy/dx = (dy/du) × (du/dx)

dy/dx = 2u × 3

dy/dx = 6u

Substituting u = 3x + 2:

dy/dx = 6(3x + 2)

dy/dx = 18x + 12

This is how derivatives are propagated through intermediate calculations.

---

## 3. Why is the Chain Rule Important in Neural Networks?

Consider this simple neural network:

Input → Hidden Neuron → Output Neuron → Loss

Suppose:

- Input = x
- First weight = w₁
- Hidden output = h₁
- Second weight = w₂
- Final output = ŷ
- Loss = L

The dependencies are:

w₁ → h₁ → ŷ → L

Our objective is to calculate:

∂L/∂w₁

This tells us how changing w₁ affects the final loss.

Using the chain rule:

∂L/∂w₁ = (∂L/∂ŷ) × (∂ŷ/∂h₁) × (∂h₁/∂w₁)

Notice that we have broken one complicated derivative into three simpler derivatives.

This is the basic idea behind backpropagation.

## 4. Chain Rule with the Neural Network from the Lecture

Your lecture considers a network where the first hidden neuron produces output O₁ and the output neuron produces O₂.

The loss depends on O₂.

### Updating an output-layer weight W₄

Suppose:

W₄ → O₂ → Loss

Then:

∂L/∂W₄ = (∂L/∂O₂) × (∂O₂/∂W₄)

This is relatively straightforward because W₄ directly affects the output neuron.

Weight update:

W₄(new) = W₄(old) - η(∂L/∂W₄)

### Updating an earlier hidden-layer weight W₁

Now consider:

W₁ → O₁ → O₂ → Loss

Here, W₁ indirectly affects the loss through O₁ and O₂.

Therefore:

∂L/∂W₁ = (∂L/∂O₂) × (∂O₂/∂O₁) × (∂O₁/∂W₁)

This is the chain rule in backpropagation.

The same principle applies to all hidden-layer weights.

---

## 5. Chain Rule in Networks with Multiple Paths

This is an important concept from your lecture.

Suppose a network has two hidden layers:

Input → Hidden Layer 1 → Hidden Layer 2 → Output → Loss

Now suppose one weight W₁ affects two neurons in the next layer, and both paths eventually contribute to the output.

The gradient must account for both paths.

Mathematically:

∂L/∂W₁ = Path 1 contribution + Path 2 contribution

For a simple network:

∂L/∂W₁ = (∂L/∂O₃₁)(∂O₃₁/∂O₂₁)(∂O₂₁/∂O₁₁)(∂O₁₁/∂W₁)

+ (∂L/∂O₃₁)(∂O₃₁/∂O₂₂)(∂O₂₂/∂O₁₁)(∂O₁₁/∂W₁)

Why addition?

Because the weight influences the loss through multiple computational paths.

Each path contributes to the total derivative.

**Important:** When multiple computational paths connect a parameter to the loss, their gradient contributions are summed.

This is the principle used by automatic differentiation frameworks such as PyTorch.

---

## 6. Important Mathematical Terminology

| Term | Meaning |
|---|---|
| Derivative | Measures how one quantity changes with another |
| Partial derivative | Derivative with respect to one variable while treating other variables as fixed |
| Chain rule | Calculates derivatives through intermediate functions |
| Gradient | Collection of partial derivatives of a function |
| Computational graph | Representation of mathematical operations and their dependencies |
| Gradient flow | How gradients propagate through a network |
| Backpropagation | Efficiently calculates gradients using the chain rule |

### Chain Rule vs Backpropagation

These are not the same thing.

- Chain Rule is a mathematical differentiation rule.
- Backpropagation is an algorithm that applies the chain rule efficiently to calculate neural network gradients.

---

# PART 2: SIGMOID ACTIVATION FUNCTION

## 7. What is the Sigmoid Function?

Sigmoid is a nonlinear activation function that converts any real-valued input into an output between 0 and 1.

It is commonly used in the output layer of binary classification neural networks.

Mathematical formula:

σ(z) = 1 / (1 + e⁻ᶻ)

Where:

- z = Input to the activation function.
- e = Euler's mathematical constant.
- σ(z) = Sigmoid output.

### Examples

| Input z | Approximate sigmoid output |
|---:|---:|
| -5 | 0.0067 |
| -2 | 0.1192 |
| -1 | 0.2689 |
| 0 | 0.5 |
| 1 | 0.7311 |
| 2 | 0.8808 |
| 5 | 0.9933 |

Notice:

- Very negative inputs produce values close to 0.
- Very positive inputs produce values close to 1.
- An input of zero produces 0.5.

## 8. Why Do We Use Sigmoid?

Suppose we are building a model to predict whether a student will pass or fail.

The output neuron produces a numerical value.

We want to convert that value into something interpretable as a probability.

Sigmoid provides an output between 0 and 1.

For example:

Model output = 0.85

We can interpret this as an estimated probability of 85% for the positive class, assuming the model has been appropriately trained and calibrated.

Using a threshold of 0.5:

- Output >= 0.5 → Class 1.
- Output < 0.5 → Class 0.

Important: The threshold is configurable and does not have to be 0.5.

## 9. Derivative of Sigmoid

This is particularly important because it connects sigmoid to the vanishing gradient problem.

Original function:

σ(z) = 1 / (1 + e⁻ᶻ)

Its derivative is:

σ'(z) = σ(z)(1 - σ(z))

This is a very useful result because we can calculate the sigmoid derivative using its output.

### Important observations

When z = 0:

σ(0) = 0.5

Derivative:

σ'(0) = 0.5 × (1 - 0.5)

σ'(0) = 0.25

The maximum sigmoid derivative is 0.25.

When z is very positive or very negative, sigmoid approaches 1 or 0 respectively.

Therefore, its derivative approaches zero.

This property becomes problematic when training deep neural networks.

---

# PART 3: VANISHING GRADIENT PROBLEM

## 10. What is the Vanishing Gradient Problem?

The Vanishing Gradient Problem occurs when gradients become extremely small as they are propagated backward through a deep neural network.

As a result, weights in earlier layers receive very small updates and learn extremely slowly.

In some cases, they may effectively stop learning.

### Simple intuition

Imagine a neural network with many hidden layers.

During backpropagation, gradients are repeatedly multiplied by derivatives from each layer.

If these derivatives are consistently small, the resulting gradient becomes smaller and smaller.

Eventually, the gradient may become extremely close to zero.

This is called vanishing gradient.

## 11. Why Does It Happen?

Let's understand it mathematically.

During backpropagation, the chain rule involves multiplying derivatives across multiple layers.

Consider a simplified network where each layer contributes a derivative of 0.2.

For one layer:

Gradient = 0.2

For two layers:

Gradient = 0.2 × 0.2 = 0.04

For three layers:

Gradient = 0.2 × 0.2 × 0.2 = 0.008

For five layers:

Gradient = 0.2⁵ = 0.00032

Notice how quickly the gradient becomes smaller.

In an actual neural network, gradients also depend on the weights, activation functions and the structure of the computational graph.

But the example demonstrates the central reason behind vanishing gradients: repeated multiplication by small derivatives.

## 12. Why is Sigmoid Responsible for Vanishing Gradients?

Recall:

σ'(z) = σ(z)(1 - σ(z))

The maximum derivative is 0.25.

Therefore, when sigmoid neurons operate in saturated regions, their derivatives are close to zero.

For example:

If sigmoid output = 0.99:

Derivative = 0.99 × 0.01

Derivative = 0.0099

This is already very small.

If multiple layers have similarly small derivatives, multiplying them during backpropagation can make the gradients extremely small.

### What does saturation mean?

Saturation occurs when the sigmoid output approaches either end of its range:

- Close to 0.
- Close to 1.

In these regions, the curve becomes almost flat.

A flat curve has a derivative close to zero.

Therefore, small changes in the input produce very small changes in the output.

This leads to weak gradient signals.

## 13. Effects of Vanishing Gradients

1. Earlier layers learn very slowly.
2. Training can become inefficient.
3. The network may fail to learn useful representations in its initial layers.
4. Increasing the network depth can make the problem worse.
5. Model performance may suffer because important features are not learned effectively.

This problem was particularly significant in traditional deep networks using sigmoid or tanh activation functions.

---

# PART 4: HOW TO REDUCE VANISHING GRADIENTS

## 14. ReLU Activation Function

ReLU stands for Rectified Linear Unit.

Formula:

ReLU(z) = max(0, z)

Its derivative is:

ReLU'(z) = 1, when z > 0

ReLU'(z) = 0, when z < 0

At z = 0, the derivative is not mathematically defined; implementations use a chosen subgradient.

### Why is ReLU useful?

For positive inputs, its derivative is 1.

Unlike sigmoid, it does not repeatedly shrink gradients through the activation derivative in its positive region.

This helps reduce vanishing gradients in many networks.

However, ReLU can introduce another problem called the Dying ReLU Problem, where neurons become inactive and produce zero gradients for their inputs.

## 15. Other Solutions

| Technique | How it helps |
|---|---|
| ReLU | Avoids small activation derivatives for positive inputs |
| He initialization | Helps maintain appropriate signal and gradient scales in ReLU networks |
| Xavier initialization | Helps maintain signal variance for suitable activation functions |
| Batch Normalization | Helps maintain more controlled activation distributions and can improve optimization |
| Residual connections | Provide shorter gradient paths through deep networks |
| LSTM / GRU | Use gated mechanisms to help preserve information and gradients over long sequences |

Important: These techniques reduce or help manage vanishing gradients; none guarantees that the problem will disappear in every architecture.

---

# PART 5: VANISHING VS EXPLODING GRADIENTS

## 16. Difference Between Vanishing and Exploding Gradients

Both are problems encountered during neural network training.

| Parameter | Vanishing Gradient | Exploding Gradient |
|---|---|---|
| Gradient magnitude | Becomes extremely small | Becomes extremely large |
| Weight updates | Very small | Excessively large |
| Training | Very slow or ineffective | Unstable |
| Common effect | Earlier layers struggle to learn | Loss may oscillate or diverge |
| Possible solutions | ReLU, initialization, residual connections | Gradient clipping, suitable initialization, normalization |

### Gradient Clipping

Gradient clipping is a technique used to prevent gradients from becoming excessively large.

It limits the magnitude of gradients before the optimizer updates parameters.

It is particularly useful for managing exploding gradients.

---

# PART 6: IMPORTANT INTERVIEW QUESTIONS

## Basic Questions

**Q1. What is the Chain Rule?**

The chain rule is a mathematical method used to differentiate composite functions by multiplying derivatives through intermediate variables.

**Q2. Why is the chain rule important in Deep Learning?**

Backpropagation uses the chain rule to calculate how each weight and bias affects the final loss.

**Q3. What is sigmoid?**

Sigmoid is a nonlinear activation function that maps real-valued inputs to outputs between 0 and 1.

**Q4. What is the formula for sigmoid?**

σ(z) = 1 / (1 + e⁻ᶻ)

**Q5. What is the derivative of sigmoid?**

σ'(z) = σ(z)(1 - σ(z))

**Q6. What is the Vanishing Gradient Problem?**

It occurs when gradients become extremely small during backward propagation, causing earlier layers to learn very slowly.

## Intermediate Questions

**Q7. Why does sigmoid contribute to vanishing gradients?**

Its derivative is at most 0.25 and approaches zero in saturated regions. Repeated multiplication of these small derivatives can cause gradients to vanish.

**Q8. Why is ReLU preferred over sigmoid in many hidden layers?**

ReLU has a derivative of 1 for positive inputs, helping avoid repeated shrinking of gradients through the activation function in that region.

**Q9. Can sigmoid still be used in modern neural networks?**

Yes. It is commonly used in binary classification output layers and gating mechanisms in architectures such as LSTMs.

**Q10. What is saturation?**

Saturation occurs when an activation function enters a region where its output changes very little despite changes in its input.

**Q11. What is the difference between backpropagation and chain rule?**

Chain rule is a mathematical rule; backpropagation is an algorithm that uses it to calculate neural network gradients.

**Q12. What is the difference between vanishing and exploding gradients?**

Vanishing gradients become extremely small, whereas exploding gradients become extremely large during backpropagation.

## Advanced Questions

**Q13. Why are earlier layers more affected by vanishing gradients?**

Their gradients depend on products of derivatives across more downstream layers, which can cause repeated shrinking.

**Q14. Does ReLU completely solve vanishing gradients?**

No. ReLU helps in positive activation regions, but gradients can still vanish because of network structure, weights and other factors. It can also cause dead neurons.

**Q15. How do residual connections help?**

They provide shortcut paths through which information and gradients can propagate more directly across layers.

**Q16. Why is sigmoid still useful despite its vanishing gradient limitation?**

It produces bounded outputs between 0 and 1, making it useful for probability-like outputs and gating mechanisms.

---

# PART 7: QUICK REVISION SHEET

| Concept | Remember |
|---|---|
| Chain Rule | Multiplies derivatives through intermediate functions |
| Backpropagation | Uses chain rule to calculate gradients |
| Sigmoid | 1 / (1 + e⁻ᶻ) |
| Sigmoid output | Between 0 and 1 |
| Sigmoid derivative | σ(z)(1 - σ(z)) |
| Maximum sigmoid derivative | 0.25 |
| Saturation | Output approaches 0 or 1 |
| Vanishing gradient | Gradients become extremely small |
| Main consequence | Earlier layers learn slowly |
| ReLU | max(0, z) |
| Exploding gradient | Gradients become extremely large |
| Gradient clipping | Limits excessive gradient magnitude |
| Residual connections | Provide shorter gradient paths |

## FINAL TAKEAWAY

**Chain Rule:** Helps calculate how changes in earlier weights affect the final loss through intermediate neurons.

**Sigmoid:** Converts numerical values into outputs between 0 and 1, but its small derivatives in saturated regions can contribute to vanishing gradients.

**Vanishing Gradient:** A problem in which gradients become too small during backpropagation, making it difficult for earlier layers to learn.

The connection between all three concepts is:

Chain Rule → Backpropagation → Gradient Flow → Vanishing Gradient Problem.

Understanding this connection is essential before studying activation functions and optimizers in greater detail.
