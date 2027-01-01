# Activation Functions in Deep Learning

## 1. What is an Activation Function?

An activation function is a mathematical function applied to the output of a neuron to determine its final activation.

Recall how an artificial neuron works:

1. Receives input features.
2. Multiplies inputs by weights.
3. Adds bias.
4. Applies an activation function.
5. Produces an output.

Mathematically:

z = WᵀX + b

a = f(z)

Where:

- X = Input features.
- W = Weights.
- b = Bias.
- z = Weighted sum.
- f = Activation function.
- a = Final neuron output.

### Why do we need activation functions?

The most important reason is to introduce nonlinearity into neural networks.

Without nonlinear activation functions, multiple layers of a neural network would behave like a single linear transformation.

This would limit the network's ability to learn complex relationships.

### Example

Consider an image classification problem.

We want to identify whether an image contains a cat or a dog.

The relationship between image pixels and the final classification is highly complex.

Nonlinear activation functions allow neural networks to learn these complex relationships.

### Two important properties to understand

Whenever you study an activation function, remember these five things:

1. Forward propagation formula.
2. Output range.
3. Derivative.
4. Advantages.
5. Disadvantages and practical applications.

---

# 2. Sigmoid Activation Function

## 2.1 What is Sigmoid?

Sigmoid is a nonlinear activation function that converts any real-valued input into a value between 0 and 1.

Mathematical formula:

σ(z) = 1 / (1 + e⁻ᶻ)

Where z is the weighted sum:

z = WᵀX + b

### Output range

0 < σ(z) < 1

Examples:

| Input | Output |
|---:|---:|
| -5 | 0.0067 |
| -2 | 0.1192 |
| -1 | 0.2689 |
| 0 | 0.5 |
| 1 | 0.7311 |
| 2 | 0.8808 |
| 5 | 0.9933 |

Notice that:

- Negative inputs produce outputs closer to 0.
- Positive inputs produce outputs closer to 1.
- Zero produces 0.5.

## 2.2 Derivative of Sigmoid

The derivative is:

σ'(z) = σ(z)(1 - σ(z))

The maximum derivative is:

σ'(z) = 0.25

This happens when z = 0.

The derivative approaches zero when the input becomes very positive or very negative.

### Why is this important?

During backpropagation, gradients are multiplied across layers using the chain rule.

If derivatives are repeatedly small, gradients can become extremely small.

This leads to the Vanishing Gradient Problem.

## 2.3 Advantages

1. Output is bounded between 0 and 1.
2. Useful for binary classification output layers.
3. Smooth and differentiable.
4. Provides probability-like outputs.
5. Useful in gating mechanisms such as LSTMs.

## 2.4 Disadvantages

**1. Vanishing Gradient Problem**

The derivative is at most 0.25 and becomes very small in saturated regions.

**2. Not Zero-Centered**

The output is always positive.

It ranges between 0 and 1, which can make optimization less convenient because gradients can have correlated directions across parameters.

**3. Computationally Expensive**

It requires exponential calculations, which are generally more expensive than simple operations such as ReLU.

## 2.5 Where is Sigmoid Used?

- Binary classification output layer.
- Logistic regression.
- LSTM and GRU gating mechanisms.
- Multilabel classification outputs.

Example:

Spam detection:

Output = 0.92

The model estimates a 92% probability of spam, assuming appropriate training and calibration.

Using a threshold of 0.5, the predicted class would be spam.

---

# 3. Tanh Activation Function

## 3.1 What is Tanh?

Tanh stands for Hyperbolic Tangent.

It is an activation function that transforms input values into a range between -1 and +1.

Mathematical formula:

tanh(z) = (eᶻ - e⁻ᶻ) / (eᶻ + e⁻ᶻ)

### Output range

-1 < tanh(z) < +1

Examples:

| Input | Output |
|---:|---:|
| -3 | -0.995 |
| -2 | -0.964 |
| -1 | -0.762 |
| 0 | 0 |
| 1 | 0.762 |
| 2 | 0.964 |
| 3 | 0.995 |

## 3.2 Derivative of Tanh

tanh'(z) = 1 - tanh²(z)

The derivative ranges between 0 and 1.

Its maximum value is 1, occurring at z = 0.

### Why was Tanh introduced?

Sigmoid has an important limitation: its output is not zero-centered.

Tanh addresses this by producing both negative and positive outputs.

Its output is centered around zero in the sense that the function is symmetric about the origin.

This can make optimization more convenient.

## 3.3 Advantages

1. Zero-centered output.
2. Output range between -1 and +1.
3. Maximum derivative is 1.
4. Often more convenient than sigmoid in hidden layers.
5. Smooth and differentiable.

## 3.4 Disadvantages

**1. Vanishing Gradient Problem**

Although its maximum derivative is 1, its derivative approaches zero when the input is very positive or negative.

Therefore, deep networks using tanh can still experience vanishing gradients.

**2. Computationally Expensive**

It involves exponential calculations.

## 3.5 Where is Tanh Used?

- Hidden layers in some neural networks.
- RNN architectures.
- LSTM candidate-state computations.
- Situations where both positive and negative representations are useful.

---

# 4. ReLU Activation Function

## 4.1 What is ReLU?

ReLU stands for Rectified Linear Unit.

It is one of the most commonly used activation functions in deep learning.

Mathematical formula:

ReLU(z) = max(0, z)

This means:

- If z is positive, output is z.
- If z is negative, output is 0.
- If z is zero, output is 0.

### Examples

| Input | ReLU output |
|---:|---:|
| -5 | 0 |
| -2 | 0 |
| -1 | 0 |
| 0 | 0 |
| 1 | 1 |
| 2 | 2 |
| 5 | 5 |

## 4.2 Derivative of ReLU

ReLU'(z) = 1, when z > 0

ReLU'(z) = 0, when z < 0

At z = 0, the mathematical derivative is undefined. Implementations choose a subgradient, commonly zero.

### Why is ReLU popular?

Consider sigmoid and tanh.

Their derivatives can become very small in saturated regions.

ReLU has a derivative of 1 in its positive region.

Therefore, it avoids shrinking gradients through the activation derivative when neurons are active.

This helps reduce the vanishing gradient problem.

Important: ReLU does not guarantee that vanishing gradients disappear throughout the entire network.

## 4.3 Advantages

1. Computationally efficient.
2. Simple mathematical operation.
3. Helps reduce vanishing gradients in active neurons.
4. Produces sparse activations because negative inputs become zero.
5. Commonly effective in deep neural networks and CNNs.

## 4.4 Disadvantages

### Dead ReLU Problem

This is the most important disadvantage.

Suppose a neuron consistently receives negative pre-activation values.

ReLU produces zero.

Its derivative is also zero.

During backpropagation, the gradient through that activation becomes zero.

As a result, the neuron's incoming weights may stop receiving useful updates through that path.

Such a neuron is called a dead neuron.

### Not Zero-Centered

Its outputs are either zero or positive.

Therefore, its output distribution is not naturally centered around zero.

## 4.5 Where is ReLU Used?

- Hidden layers in CNNs.
- Deep feedforward neural networks.
- Image classification.
- Feature extraction networks.

---

# 5. Leaky ReLU

## 5.1 Why was Leaky ReLU introduced?

ReLU has a problem called the Dead ReLU Problem.

For negative inputs:

ReLU(z) = 0

And its derivative is also zero.

Therefore, neurons can become inactive.

Leaky ReLU was introduced to address this limitation.

## 5.2 Formula

Leaky ReLU(z) = max(αz, z)

Where α is a small positive constant.

A common example is:

α = 0.01

Therefore:

Leaky ReLU(z) = z, when z > 0

Leaky ReLU(z) = 0.01z, when z < 0

### Examples

| Input | Leaky ReLU output (α = 0.01) |
|---:|---:|
| -5 | -0.05 |
| -2 | -0.02 |
| -1 | -0.01 |
| 0 | 0 |
| 1 | 1 |
| 2 | 2 |
| 5 | 5 |

## 5.3 Derivative

Leaky ReLU'(z) = 1, when z > 0

Leaky ReLU'(z) = α, when z < 0

For α = 0.01:

- Positive input → derivative 1.
- Negative input → derivative 0.01.

Unlike ReLU, the negative region has a small nonzero gradient.

This allows negative-side neurons to continue receiving gradient signals.

## 5.4 Advantages

1. Reduces the Dead ReLU Problem.
2. Maintains a nonzero gradient for negative inputs.
3. Computationally efficient.
4. Preserves the positive-region behaviour of ReLU.

## 5.5 Disadvantages

1. The value of α must be selected.
2. It is not zero-centered.
3. The small negative gradient can still lead to slow learning in that region.
4. It does not guarantee that all neurons remain useful.

## 5.6 Where is it Used?

- Deep neural networks.
- CNN architectures.
- Models where standard ReLU produces too many inactive neurons.

---

# 6. Parametric ReLU (PReLU)

## 6.1 What is PReLU?

PReLU stands for Parametric Rectified Linear Unit.

It is similar to Leaky ReLU, but the negative slope is learnable.

### Formula

PReLU(z) = max(αz, z)

The difference is that α is learned during training rather than being a fixed constant.

### Difference between Leaky ReLU and PReLU

| Feature | Leaky ReLU | PReLU |
|---|---|---|
| Negative slope | Fixed | Learnable |
| Alpha | Constant | Trainable parameter |
| Learning | Does not learn alpha | Learns alpha |
| Flexibility | Lower | Higher |
| Complexity | Simpler | Slightly more complex |

### Advantages

1. Learns the negative slope from data.
2. Reduces the dead neuron problem.
3. More flexible than Leaky ReLU.

### Disadvantages

1. Introduces additional trainable parameters.
2. May increase overfitting risk in some settings.
3. Requires additional parameter learning.

### Where is it Used?

- CNN architectures.
- Computer vision.
- Networks where learning the negative slope can improve performance.

---

# 7. ELU Activation Function

## 7.1 What is ELU?

ELU stands for Exponential Linear Unit.

It was introduced to improve certain limitations of ReLU and its variants.

### Formula

ELU(z) = z, when z > 0

ELU(z) = α(eᶻ - 1), when z ≤ 0

Where α is a positive parameter controlling the negative region.

### How does it work?

For positive inputs:

ELU behaves exactly like ReLU.

For negative inputs:

Instead of producing zero or a small negative linear value, ELU produces a smooth negative output.

As z becomes very negative, the output approaches -α.

### Examples (α = 1)

| Input | ELU output |
|---:|---:|
| -3 | -0.950 |
| -2 | -0.865 |
| -1 | -0.632 |
| 0 | 0 |
| 1 | 1 |
| 2 | 2 |
| 3 | 3 |

## 7.2 Derivative

ELU'(z) = 1, when z > 0

ELU'(z) = αeᶻ, when z ≤ 0

For negative inputs, the derivative is positive but approaches zero as z becomes very negative.

## 7.3 Advantages

1. Reduces the dead ReLU problem because negative outputs are not simply clamped to zero.
2. Produces negative as well as positive outputs.
3. Can produce approximately zero-centered activations depending on the data distribution and α.
4. Smooth negative region.

## 7.4 Disadvantages

1. Uses exponential calculations in the negative region.
2. More computationally expensive than ReLU.
3. Gradients can still become small for very negative inputs.
4. Does not guarantee zero-mean activations.

## 7.5 Where is ELU Used?

- Deep neural networks.
- Some CNN architectures.
- Situations where smooth negative activations are useful.

---

# 8. Softmax Activation Function

## 8.1 What is Softmax?

Softmax is an activation function generally used in the output layer for mutually exclusive multiclass classification problems.

It converts multiple raw output scores into a probability distribution.

### Example

Suppose we have an image classification model.

It must identify whether an image contains:

- Cat.
- Dog.
- Monkey.
- Horse.

The output layer contains four neurons, one for each class.

Each neuron produces a raw score called a logit.

We need to convert these scores into probabilities.

This is where Softmax is used.

## 8.2 Softmax Formula

Softmax(zᵢ) = eᶻⁱ / Σⱼ eᶻʲ

Where:

- zᵢ = Logit for a particular class.
- e = Euler's constant.
- Denominator = Sum of exponentials of all class logits.
- Number of output classes = Number of logits.

### Important properties

1. Each output probability lies between 0 and 1.
2. The sum of all output probabilities is 1.
3. The class with the highest logit also has the highest softmax probability.

## 8.3 Numerical Example

Suppose the neural network generates these logits:

| Class | Logit |
|---|---:|
| Cat | -1 |
| Dog | 0 |
| Monkey | 3 |
| Horse | 5 |

Step 1: Apply the exponential function.

| Class | Exponential |
|---|---:|
| Cat | e⁻¹ = 0.3679 |
| Dog | e⁰ = 1 |
| Monkey | e³ = 20.0855 |
| Horse | e⁵ = 148.4132 |

Step 2: Calculate the denominator.

Sum = 0.3679 + 1 + 20.0855 + 148.4132

Sum ≈ 169.8666

Step 3: Calculate each probability.

Cat:

0.3679 / 169.8666 ≈ 0.0022

Dog:

1 / 169.8666 ≈ 0.0059

Monkey:

20.0855 / 169.8666 ≈ 0.1183

Horse:

148.4132 / 169.8666 ≈ 0.8737

### Final result

| Class | Probability |
|---|---:|
| Cat | 0.22% |
| Dog | 0.59% |
| Monkey | 11.83% |
| Horse | 87.37% |

The highest probability belongs to Horse.

Therefore, the model predicts Horse.

The probabilities sum to approximately 100%.

## 8.4 Why Can't We Simply Use Sigmoid for Multiclass Classification?

Sigmoid applies independently to each output.

Therefore, the probabilities do not necessarily sum to 1.

For mutually exclusive multiclass classification, we generally want one probability distribution across all classes.

Softmax achieves this.

However, sigmoid is appropriate for multilabel classification, where multiple classes can be true simultaneously.

## 8.5 Where is Softmax Used?

- Image classification.
- Handwritten digit recognition.
- Object category classification.
- Text classification with mutually exclusive classes.
- Language models for next-token prediction.

Important: Softmax is not generally used for multilabel classification. Sigmoid is usually used independently for each label.

---

# PART 9: COMPARISON OF ALL ACTIVATION FUNCTIONS

## 9.1 Mathematical Comparison

| Function | Output range | Derivative |
|---|---|---|
| Sigmoid | (0, 1) | σ(z)(1 - σ(z)) |
| Tanh | (-1, 1) | 1 - tanh²(z) |
| ReLU | [0, ∞) | 0 or 1 |
| Leaky ReLU | (-∞, ∞) | α or 1 |
| PReLU | (-∞, ∞) | α or 1 |
| ELU | (-α, ∞) | αeᶻ or 1 |
| Softmax | Each output (0, 1), sum = 1 | Depends on all class outputs |

## 9.2 Advantages and Disadvantages

| Function | Main advantage | Main disadvantage |
|---|---|---|
| Sigmoid | Probability-like output | Vanishing gradients |
| Tanh | Zero-centered output | Vanishing gradients |
| ReLU | Fast and simple | Dead ReLU |
| Leaky ReLU | Nonzero negative gradient | Fixed negative slope |
| PReLU | Learnable negative slope | Additional parameters |
| ELU | Smooth negative region | Exponential computation |
| Softmax | Multiclass probability distribution | Sensitive to large logit differences; can saturate |

---

# PART 10: WHICH ACTIVATION FUNCTION SHOULD WE USE?

This is one of the most important practical and interview questions.

There is no single activation function that is best for every problem.

The selection depends on the network architecture and the task.

### 1. Hidden layers

Common choices:

- ReLU.
- Leaky ReLU.
- GELU.
- SiLU.
- ELU.

ReLU is a common starting point for conventional feedforward networks and CNNs.

### 2. Binary Classification

Output layer:

Sigmoid

Example:

Predict whether an email is spam or not spam.

One output neuron produces a probability-like score.

### 3. Multiclass Classification

Output layer:

Softmax

Example:

Predict whether an image contains a cat, dog, monkey or horse, with exactly one correct class.

### 4. Multilabel Classification

Output layer:

Sigmoid

Example:

An image may simultaneously contain:

- A person.
- A car.
- A dog.

Each label is predicted independently.

### 5. Regression

Output layer:

Linear activation (no nonlinear activation).

Example:

Predicting house prices.

The output should not be restricted to a probability range.

---

# PART 11: IMPORTANT INTERVIEW QUESTIONS

### Q1. Why do we need activation functions?

They introduce nonlinearity, allowing neural networks to learn complex relationships.

### Q2. Why is ReLU preferred over sigmoid in many hidden layers?

ReLU has a derivative of 1 in its positive region, which helps avoid repeated shrinking of gradients through the activation function in that region. It is also computationally efficient.

### Q3. What is the vanishing gradient problem?

Gradients become extremely small during backpropagation, causing earlier layers to learn very slowly.

### Q4. What is the dead ReLU problem?

When a neuron consistently receives negative pre-activation values, ReLU produces zero and its gradient becomes zero. The neuron may stop learning.

### Q5. What is the difference between Leaky ReLU and PReLU?

Leaky ReLU uses a fixed negative slope, whereas PReLU learns the negative slope during training.

### Q6. Why is Tanh considered better than Sigmoid in some hidden-layer situations?

Tanh produces zero-centered outputs between -1 and +1, which can make optimization more convenient.

### Q7. Does Tanh completely solve vanishing gradients?

No. Its derivative also approaches zero in saturated regions.

### Q8. What is the main difference between ReLU and ELU?

ReLU outputs zero for negative inputs, whereas ELU produces smooth negative outputs that approach -α.

### Q9. Why do we use Softmax?

To convert multiple class logits into a normalized probability distribution for mutually exclusive multiclass classification.

### Q10. Can we use Softmax for binary classification?

Yes, a two-output Softmax can represent binary classification. However, a single sigmoid output is often simpler and more common.

### Q11. Why is Sigmoid used in LSTM?

It controls gates by producing values between 0 and 1, allowing the network to regulate how much information is retained or discarded.

### Q12. What is the difference between multiclass and multilabel classification?

Multiclass classification selects one class among several mutually exclusive classes.

Multilabel classification allows multiple classes to be true simultaneously.

---

# PART 12: QUICK REVISION CHEAT SHEET

| Activation | Formula | Output |
|---|---|---|
| Sigmoid | 1/(1 + e⁻ᶻ) | 0 to 1 |
| Tanh | (eᶻ - e⁻ᶻ)/(eᶻ + e⁻ᶻ) | -1 to 1 |
| ReLU | max(0, z) | 0 to ∞ |
| Leaky ReLU | max(αz, z) | Negative and positive |
| PReLU | max(αz, z) | Negative and positive |
| ELU | z or α(eᶻ - 1) | -α to ∞ |
| Softmax | eᶻⁱ / Σeᶻʲ | Probabilities summing to 1 |

## Final Things to Remember

- Sigmoid: Binary classification output and gating.
- Tanh: Zero-centered activation.
- ReLU: Common hidden-layer activation.
- Leaky ReLU: Addresses dead ReLU using a fixed negative slope.
- PReLU: Learns the negative slope.
- ELU: Smooth negative activation.
- Softmax: Mutually exclusive multiclass classification.

**The evolution to remember:**

Sigmoid → Tanh → ReLU → Leaky ReLU / PReLU → ELU

This is a conceptual progression of solutions to different limitations, not a rule that every newer activation is universally better than the previous one.
