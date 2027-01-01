# Loss Functions and Activation Function Selection

**Reference:** Krish Naik – Deep Learning Lectures 354–358  
**Topics:** Activation Function Selection, Loss Function vs Cost Function, Regression Loss Functions, Classification Loss Functions.

---

# 1. Which Activation Function Should We Apply When?

Before understanding loss functions, we need to understand how to select an appropriate activation function for a neural network.

The selection depends mainly on:
- The type of problem.
- The expected output.
- The number of classes.
- Whether the problem is regression or classification.

## 1.1 Activation Functions in Hidden Layers

Hidden layers are responsible for learning patterns and extracting useful representations from input data.

Common activation functions used in hidden layers include:

- ReLU
- Leaky ReLU
- Parametric ReLU (PReLU)
- ELU
- GELU
- SiLU

**ReLU is a common starting choice** for conventional feedforward neural networks and CNNs.

Why not use sigmoid or tanh everywhere?

Because their derivatives become very small in saturated regions, which can cause the vanishing gradient problem in deep networks.

However, sigmoid and tanh are still useful in specific architectures, especially gating mechanisms in LSTMs and GRUs.

## 1.2 Activation Functions in Output Layers

The output activation function depends on the prediction task.

| Problem | Output activation | Example |
|---|---|---|
| Binary classification | Sigmoid | Spam / Not spam |
| Multiclass classification | Softmax | Cat / Dog / Horse |
| Multilabel classification | Sigmoid | Image containing multiple objects |
| Regression | Linear / None | House price prediction |

### Binary Classification

Example: Predict whether an email is spam or not spam.

Output layer:
- One neuron.
- Sigmoid activation.

The output represents the estimated probability of the positive class.

If the output is 0.85, the model estimates an 85% probability of spam.

A threshold of 0.5 can be used to convert this probability into a class prediction.

### Multiclass Classification

Example: Classify an image into one of the following:

- Cat
- Dog
- Horse

Output layer:
- Three neurons.
- Softmax activation.

Softmax converts the raw scores into a probability distribution whose values sum to 1.

The class with the highest probability is selected.

### Multilabel Classification

Example: An image can simultaneously contain:

- A person.
- A car.
- A dog.

Output layer:
- One neuron per label.
- Independent sigmoid activations.

Multiple labels can be predicted as positive simultaneously.

### Regression

Example: Predict the price of a house.

Output layer:
- Usually one neuron.
- Linear activation or no activation.

Why?

Because the output should not be restricted to a range between 0 and 1.

A linear output can produce any real-valued prediction.

---

# 2. Loss Function vs Cost Function

## 2.1 What is a Loss Function?

A loss function measures the prediction error for an individual training example.

In simple words:

It tells us how far the model's prediction is from the actual answer.

Suppose we are developing a house price prediction model.

Actual price = 50 lakh

Predicted price = 48 lakh

The prediction error is:

Error = Actual - Predicted

Error = 50 - 48 = 2 lakh

A loss function converts this prediction error into a numerical value that can be used during model training.

Mathematically:

L(y, ŷ)

Where:

- L = Loss.
- y = Actual output.
- ŷ = Predicted output.

One example of a loss function is squared error:

L = (y - ŷ)²

For our example:

L = (50 - 48)²

L = 4

## 2.2 What is a Cost Function?

A cost function generally represents the aggregate loss across multiple training examples.

Instead of calculating the error for only one example, we calculate the average or sum of errors across a dataset or batch.

For Mean Squared Error:

J(W,b) = (1/n) Σ (yᵢ - ŷᵢ)²

Where:

- n = Number of training examples.
- yᵢ = Actual output of the ith example.
- ŷᵢ = Predicted output.
- W = Weights.
- b = Bias.
- J = Cost.

### Numerical Example

Consider three house price predictions:

| Example | Actual | Predicted | Squared Error |
|---|---:|---:|---:|
| 1 | 50 | 48 | 4 |
| 2 | 60 | 65 | 25 |
| 3 | 70 | 68 | 4 |

Total squared error:

4 + 25 + 4 = 33

Mean squared error:

J = 33 / 3

J = 11

The overall cost is 11.

## 2.3 Difference Between Loss and Cost Function

| Loss Function | Cost Function |
|---|---|
| Measures error for an individual example. | Aggregates losses across multiple examples. |
| Usually calculated for one prediction. | Usually calculated for a batch or dataset. |
| Example: (yᵢ - ŷᵢ)² | Example: (1/n) Σ Lᵢ |

**Important:** In modern machine learning, loss and cost are frequently used interchangeably. This distinction is a useful convention rather than a strict universal definition.

### How does this connect to training?

The training process generally follows:

1. Pass input data through the neural network.
2. Calculate predictions.
3. Calculate loss.
4. Use backpropagation to calculate gradients.
5. Use an optimizer to update weights.
6. Repeat the process.

The objective is to minimize the loss or cost.

---

# 3. Regression Loss Functions

## 3.1 What is Regression?

Regression is a supervised learning problem where the model predicts a continuous numerical value.

Examples:

- House price prediction.
- Temperature prediction.
- Salary prediction.
- Sales forecasting.
- Electricity consumption prediction.

Important regression loss functions:

1. Mean Squared Error (MSE)
2. Mean Absolute Error (MAE)
3. Huber Loss
4. Root Mean Squared Error (RMSE)

---

## 3.2 Mean Squared Error (MSE)

**Definition:**

Mean Squared Error calculates the average squared difference between actual and predicted values.

### Formula

MSE = (1/n) Σ (yᵢ - ŷᵢ)²

For one example:

L = (y - ŷ)²

### Numerical Example

| Actual | Predicted | Error | Squared Error |
|---:|---:|---:|---:|
| 100 | 90 | 10 | 100 |
| 200 | 190 | 10 | 100 |
| 300 | 280 | 20 | 400 |

MSE = (100 + 100 + 400) / 3

MSE = 600 / 3

**MSE = 200**

### Why do we square the error?

There are two important reasons:

1. Positive and negative errors do not cancel each other.
2. Larger errors receive disproportionately higher penalties.

Example:

| Error | Squared Error |
|---:|---:|
| 2 | 4 |
| 5 | 25 |
| 10 | 100 |
| 20 | 400 |

Notice how quickly the penalty increases.

### Advantages

- Differentiable and suitable for gradient-based optimization.
- Penalizes large errors heavily.
- Mathematically convenient.
- Useful when large prediction errors must be strongly discouraged.

### Disadvantages

**Sensitive to outliers.**

Because the errors are squared, an extremely large prediction error can dominate the overall loss.

### When should we use MSE?

Use MSE when:

- The dataset does not contain significant outliers.
- Large prediction errors should receive higher penalties.
- Smooth optimization is important.

### Practical applications

- House price prediction.
- Temperature forecasting.
- Sales prediction.
- General numerical regression tasks.

---

## 3.3 Mean Absolute Error (MAE)

**Definition:**

Mean Absolute Error calculates the average absolute difference between actual and predicted values.

### Formula

MAE = (1/n) Σ |yᵢ - ŷᵢ|

For one example:

L = |y - ŷ|

### Numerical Example

| Actual | Predicted | Absolute Error |
|---:|---:|---:|
| 100 | 90 | 10 |
| 200 | 190 | 10 |
| 300 | 280 | 20 |

MAE = (10 + 10 + 20) / 3

**MAE = 13.33**

### Why is MAE more robust to outliers?

Because it uses absolute errors rather than squared errors.

Consider:

| Error | Squared Error | Absolute Error |
|---:|---:|---:|
| 2 | 4 | 2 |
| 5 | 25 | 5 |
| 10 | 100 | 10 |
| 100 | 10000 | 100 |

MSE gives significantly more relative importance to the large error.

MAE penalizes the error linearly.

### Advantages

- More robust to outliers than MSE.
- Easy to understand.
- Expressed in the same units as the target.
- Does not disproportionately penalize large errors.

### Disadvantages

- Not differentiable at zero error.
- Has constant gradient magnitude away from zero.
- Optimization can be less smooth around zero.

MAE can still be optimized using subgradients and gradient-based optimization methods.

### When should we use MAE?

Use MAE when:

- The dataset contains outliers.
- You want to minimize average absolute prediction error.
- Large errors should not dominate the loss.

---

## 3.4 Huber Loss

**Definition:**

Huber Loss combines the advantages of MSE and MAE.

It behaves like MSE for smaller errors and like MAE for larger errors.

This provides a balance between smooth optimization and robustness to outliers.

### Formula

Let:

e = y - ŷ

Then:

Lδ(e) =

For |e| ≤ δ:

L = 0.5 × e²

For |e| > δ:

L = δ × (|e| - 0.5 × δ)

Where:

- e = Prediction error.
- δ = Threshold hyperparameter.

### How does it work?

There are two conditions.

**Condition 1: Small Error**

When:

|e| ≤ δ

Huber behaves like squared error.

L = 0.5 × e²

**Condition 2: Large Error**

When:

|e| > δ

Huber behaves linearly.

L = δ × (|e| - 0.5 × δ)

This prevents large errors from dominating the loss as strongly as they do in MSE.

### Numerical Example

Suppose:

δ = 1

| Error | Huber Loss |
|---:|---:|
| 0.5 | 0.125 |
| 1 | 0.5 |
| 2 | 1.5 |
| 5 | 4.5 |

### Advantages

- More robust to outliers than MSE.
- Smooth around zero.
- Combines quadratic and linear penalties.
- Useful when a dataset contains some outliers.

### Disadvantages

- Requires selecting the δ parameter.
- Slightly more complex than MSE and MAE.
- Performance depends on the selected threshold.

### When should we use Huber Loss?

When the regression dataset contains outliers, but we still want smooth optimization for smaller errors.

---

## 3.5 Root Mean Squared Error (RMSE)

**Definition:**

RMSE is the square root of Mean Squared Error.

### Formula

RMSE = √[(1/n) Σ (yᵢ - ŷᵢ)²]

Or:

RMSE = √MSE

### Numerical Example

Suppose:

MSE = 200

Then:

RMSE = √200

**RMSE ≈ 14.14**

### Advantages

- Penalizes large errors heavily.
- Expressed in the same units as the target.
- Useful for evaluating regression performance.
- Easy to interpret alongside actual target values.

### Disadvantages

- Sensitive to outliers.
- Large errors can strongly affect the result.

### When should we use RMSE?

Use RMSE when large prediction errors should be penalized heavily and you want an evaluation metric in the original target units.

**Important:** Minimizing RMSE gives the same optimal parameter values as minimizing MSE, because square root is a monotonically increasing function for nonnegative values.

---

## 3.6 Comparison of Regression Loss Functions

| Feature | MSE | MAE | Huber | RMSE |
|---|---|---|---|---|
| Squares errors | Yes | No | For small errors | Yes, then root |
| Outlier sensitivity | High | Lower | Moderate | High |
| Smooth at zero | Yes | No | Yes | Yes |
| Original target units | No | Yes | Depends on definition | Yes |
| Main application | Training/evaluation | Training/evaluation | Training/evaluation | Mainly evaluation |

### MSE vs MAE: Practical Example

Suppose we are predicting employee salaries.

Most predictions have errors between ₹2,000 and ₹5,000.

However, one prediction has an error of ₹1,00,000.

- MSE gives a very large penalty to that prediction.
- MAE gives a penalty proportional to the error.
- Huber gives a quadratic penalty for smaller errors and a linear penalty for larger errors.

This is the main difference between these loss functions.

---

# 4. Classification Loss Functions

## 4.1 What is Classification?

Classification is a supervised learning problem where the model predicts a class or category.

Examples:

- Spam detection.
- Fraud detection.
- Disease classification.
- Cat vs Dog classification.
- Sentiment analysis.

Important classification loss functions:

1. Binary Cross Entropy (BCE)
2. Categorical Cross Entropy (CCE)
3. Sparse Categorical Cross Entropy (SCCE)

---

## 4.2 Binary Cross Entropy (BCE)

**Definition:**

Binary Cross Entropy measures the difference between actual binary labels and predicted probabilities.

It is used for binary classification.

Examples:

- Spam / Not spam.
- Fraud / Not fraud.
- Positive / Negative.
- Pass / Fail.

### Formula

BCE = -[y log(ŷ) + (1-y) log(1-ŷ)]

Where:

- y = Actual label (0 or 1).
- ŷ = Predicted probability.
- log = Natural logarithm.

### Understanding the Formula

There are two cases.

**Case 1: Actual Label = 1**

If:

y = 1

Then:

BCE = -log(ŷ)

The model should predict a probability close to 1.

**Case 2: Actual Label = 0**

If:

y = 0

Then:

BCE = -log(1-ŷ)

The model should predict a probability close to 0.

### Numerical Example

Suppose:

Actual output:

y = 1

Predicted probability:

ŷ = 0.9

Then:

BCE = -log(0.9)

BCE ≈ 0.1053

Now suppose the model predicts:

ŷ = 0.1

Then:

BCE = -log(0.1)

BCE ≈ 2.3026

Notice:

- Correct confident prediction → Low loss.
- Incorrect confident prediction → High loss.

### Advantages

- Suitable for binary classification.
- Penalizes incorrect confident predictions heavily.
- Works with sigmoid output probabilities.
- Differentiable and suitable for gradient-based learning.

### Disadvantages

- Requires numerical stability handling for extreme probabilities.
- Can be affected by noisy labels.
- Class imbalance may require class weighting or other techniques.

### When should we use BCE?

When solving binary classification with one output probability.

### Practical Applications

- Spam detection.
- Fraud detection.
- Medical binary classification.
- Customer churn prediction.

---

## 4.3 Categorical Cross Entropy (CCE)

**Definition:**

Categorical Cross Entropy is used for multiclass classification when target labels are represented using one-hot encoding.

Example:

Suppose we want to classify an image into one of three categories:

- Cat
- Dog
- Horse

### Step 1: One-Hot Encoding

Each category is converted into a vector.

| Category | One-Hot Representation |
|---|---|
| Cat | [1, 0, 0] |
| Dog | [0, 1, 0] |
| Horse | [0, 0, 1] |

This process is called One-Hot Encoding.

### Step 2: Model Prediction

Suppose the model predicts:

ŷ = [0.1, 0.7, 0.2]

This means:

- Cat: 10%
- Dog: 70%
- Horse: 20%

Suppose the actual class is Dog.

Then:

y = [0, 1, 0]

### Step 3: Calculate Categorical Cross Entropy

Formula:

CCE = -Σ yⱼ log(ŷⱼ)

Where:

- C = Number of classes.
- yⱼ = Actual one-hot encoded value.
- ŷⱼ = Predicted probability for class j.

Substituting:

CCE = -[0 log(0.1) + 1 log(0.7) + 0 log(0.2)]

Therefore:

CCE = -log(0.7)

**CCE ≈ 0.3567**

The model gets a relatively low loss because it assigned 70% probability to the correct class.

### Advantages

- Suitable for multiclass classification.
- Works with one-hot encoded labels.
- Penalizes incorrect confident predictions.
- Provides a useful objective for probability-based classification.

### Disadvantages

- Requires one-hot encoded target labels in the conventional implementation.
- Can be affected by noisy labels.
- Requires appropriate numerical handling.

### When should we use CCE?

When:

- There are more than two mutually exclusive classes.
- Target labels are one-hot encoded.
- The model produces class probabilities using Softmax.

---

## 4.4 Sparse Categorical Cross Entropy (SCCE)

**Definition:**

Sparse Categorical Cross Entropy is also used for multiclass classification.

The major difference is the representation of target labels.

In CCE, labels are one-hot encoded.

In SCCE, labels are represented using integer class indices.

### Example

Suppose we have three categories:

| Category | Categorical Representation | Sparse Representation |
|---|---|---|
| Cat | [1, 0, 0] | 0 |
| Dog | [0, 1, 0] | 1 |
| Horse | [0, 0, 1] | 2 |

Instead of storing the complete one-hot vector, we store the class index.

### Formula

For one example:

SCCE = -log(ŷₖ
