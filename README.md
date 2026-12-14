# Python Course

This repository contains Python, data science, machine learning, feature engineering, and deep learning study materials. The learning resources are organized into notebooks for hands-on practice and Markdown files for focused theory and interview preparation.

## Repository Structure

### `Basics/`

Core Python and data-analysis notebooks:

1. **Python functions and standard libraries** - `Python_Course_module1.ipynb`
   - Function definitions, parameters, return values, lambda functions
   - `map`, `filter`, and built-in utility functions
   - Standard libraries and basic Python concepts
2. **NumPy** - `Python_Course_Module2.ipynb`
   - Arrays, indexing, slicing, broadcasting, reshaping, and aggregation
3. **Pandas** - `Python_course_module3.ipynb`
   - Series, DataFrames, data selection, filtering, and basic manipulation
4. **Data manipulation** - `DataManipulationModule4.ipynb`
   - Loading and inspecting data, missing values, filtering, grouping, and analysis
   - Uses `sales_data.csv`
5. **Matplotlib** - `MatplotlibModule5.ipynb`
   - Line plots, scatter plots, bar charts, histograms, subplots, and customization
6. **Seaborn** - `SeabornModule6.ipynb`
   - Scatter, line, bar, box, histogram, and statistical plots
7. **SQL with SQLite** - `SqliteModule7.ipynb`
   - SQL fundamentals and SQLite database operations from Python

### `Assignments/`

Practice notebooks:

- `list.ipynb` - Python list exercises
- `Loops.ipynb` - loop exercises using `for` and `while`

### `Feature_Engineering/`

Data preprocessing and feature engineering notebooks:

- `1_0_+Handling+Missing+values+(1).ipynb` - MCAR, MAR, MNAR, and missing-value imputation
- `2_0_Handling+Imbalance+Dataset.ipynb` - handling imbalanced datasets and downsampling
- `3_0_SMOTE.ipynb` - synthetic minority oversampling using SMOTE
- `4_0_Handling+Outliers.ipynb` - five-number summaries and box plots
- `5.0-Nominal+or+OHE.ipynb` - nominal variables and one-hot encoding
- `7.0-Label+and+Ordinal.ipynb` - label and ordinal encoding
- `8.0-Target+Guided+Ordinal+Encoding.ipynb` - target-guided ordinal encoding

### `Regression/`

- `Practical_Simple_Linear_Regression_Explained.ipynb` - theory, implementation, train/test splitting, scaling, OLS, prediction, and regression metrics
- `ReadMe.md` - short folder note

### `DeepLearning/`

Deep learning theory and interview notes:

- `L01)Introduction.md` - AI, ML, deep learning, neural networks, applications, limitations, and terminology
- `L02) Perceptron.md` - perceptron theory, weights, bias, activation, learning rule, decision boundaries, XOR, and interview questions
- `L03)ANN_Intuition.md` - ANN architecture, forward propagation, backpropagation, parameters, epochs, batches, and learning process
- `L04)Backpropogation.md` - backpropagation, gradients, the chain rule, and weight updates with gradient descent

### `ANN_project/`

Reserved folder for an artificial neural network project.

## Suggested Learning Path

1. Start with the notebooks in `Basics/` to learn Python, NumPy, Pandas, visualization, and SQLite.
2. Complete the exercises in `Assignments/`.
3. Practice preprocessing techniques in `Feature_Engineering/`.
4. Study simple linear regression in `Regression/`.
5. Read the deep learning notes in `DeepLearning/` in lecture order.

## Requirements

A Jupyter notebook environment is recommended. Common packages used in the repository include:

- Python
- Jupyter Notebook or JupyterLab
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Statsmodels
- SQLite (available through Python's built-in `sqlite3` module)
