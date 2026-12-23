# Polynomial Regression: How Linear Models Learn Nonlinear Relationships

A hands-on machine learning project exploring how polynomial feature
engineering can help linear regression models capture nonlinear
patterns. The project uses the California Housing dataset and compares
ordinary Linear Regression with Ridge Regression after polynomial
feature transformation.

The work follows the learning process documented in the accompanying
article:

**Article:** [Polynomial Regression: How Linear Models Learn Nonlinear
Relationships](https://medium.com/@adedokunjuliusayobami/polynomial-regression-how-linear-models-learn-nonlinear-relationships-1430c7402199)

------------------------------------------------------------------------

## Table of Contents

-   [Project Overview](#project-overview)
-   [Learning Objectives](#learning-objectives)
-   [Understanding Polynomial
    Regression](#understanding-polynomial-regression)
-   [Dataset](#dataset)
-   [Project Workflow](#project-workflow)
-   [Experiments and Results](#experiments-and-results)
-   [Model Evaluation and
    Diagnostics](#model-evaluation-and-diagnostics)
-   [Key Observations](#key-observations)
-   [Technologies](#technologies)
-   [Running the Project](#running-the-project)
-   [Limitations and Further Work](#limitations-and-further-work)
-   [References](#references)

## Project Overview

Linear Regression models are linear with respect to their coefficients.
When the relationship between the input features and target is
nonlinear, fitting a linear model directly to the original features may
fail to capture important patterns.

Polynomial Regression addresses this by transforming the input features
into polynomial terms---such as squares, cubes, and interaction
terms---and then fitting a regression estimator to the transformed data.

**Polynomial feature generation is a preprocessing step, not a separate
predictive estimator.** The transformed features can be used with Linear
Regression, Ridge, Lasso, or Elastic Net.

This project investigates whether polynomial features improve California
house-value predictions and how model complexity and regularization
affect generalization.

## Learning Objectives

-   Understand how polynomial feature transformation works.
-   Understand polynomial degree and interaction features.
-   See why a linear estimator can model nonlinear relationships in the
    original inputs.
-   Use `PolynomialFeatures` inside a scikit-learn `Pipeline`.
-   Tune polynomial degree and Ridge's `alpha` with `GridSearchCV`.
-   Understand Cartesian-product parameter grids and cross-validation
    fit counts.
-   Evaluate models using MSE, RMSE, and R².
-   Use cross-validation, actual-versus-predicted plots, learning
    curves, residual plots, and Q-Q plots to investigate model
    behaviour.
-   Recognize the relationship between model complexity, overfitting,
    and generalization.

### Number of generated features

For `PolynomialFeatures` with `degree=d`, `interaction_only=False`, and
all degrees from 1 through `d`, the number of output features
**excluding the bias column** is:

For example, with 3 input features and degree 2, the transformation
produces 9 features excluding the bias column: 3 first-degree terms and
6 degree-2 terms.

The number of features can grow rapidly as either the input-feature
count or polynomial degree increases. This affects memory use,
computation time, and the risk of overfitting.

## Dataset

The project uses the **California Housing dataset** (`housing.csv`).

-   Original shape: 20,640 rows and 10 columns.
-   Target: `median_house_value`.
-   Input features: 9.
-   The input data contains numerical features and the categorical
    feature `ocean_proximity`.
-   `total_bedrooms` contains 207 missing values.

### Data preparation

1.  Read the CSV file with Pandas.
2.  Inspect the first rows, shape, descriptive statistics, and
    missing-value counts.
3.  Drop rows containing missing values for this learning experiment.
4.  Separate the target (`median_house_value`) from the input features.
5.  One-hot encode `ocean_proximity` using
    `pd.get_dummies(..., drop_first=True)`.
6.  Split the data into training and test sets using an 80/20 split and
    `random_state=42`.

After dropping missing rows, the dataset contains 20,433 observations.
After encoding the categorical feature, the input matrix contains 12
features.

> **Preprocessing note:** For a production-quality workflow, put learned
> preprocessing steps such as imputation and one-hot encoding inside a
> scikit-learn pipeline, and fit them only on each training fold. This
> project uses a simplified preparation workflow to focus on polynomial
> features. The polynomial transformation and scaling themselves are
> placed inside the pipeline so they are fitted separately within each
> cross-validation training fold.

## Project Workflow

### 1. Train-test split

The data is split into: - 80% training data. - 20% test data.

The test set is held out for final evaluation. Hyperparameter selection
is performed using cross-validation on the training data.

### 2. Linear Regression with polynomial features

The first experiment uses a pipeline containing:

1.  `PolynomialFeatures(include_bias=False)`
2.  `StandardScaler()`
3.  `LinearRegression()`

The polynomial degree is tuned over `[1, 2, 3, 4, 5]` using
`GridSearchCV`, with: - Scoring: `r2` - Cross-validation folds: 5 -
Parallel jobs: `n_jobs=-1`

There is one parameter with five candidate values, so the grid contains
5 combinations. With 5-fold cross-validation, this requires 25
cross-validation fits. With the default `refit=True`, GridSearchCV
performs one additional fit on the complete training set using the best
configuration: 26 fits in total.

**Result:** GridSearchCV selected degree 1. For this experiment and
search range, higher polynomial degrees did not improve the
cross-validation R² score for ordinary Linear Regression.

### 3. Ridge Regression with polynomial features

The second experiment uses:

1.  `PolynomialFeatures(include_bias=False)`
2.  `StandardScaler()`
3.  `Ridge()`

Two hyperparameters are tuned:

-   `poly__degree`: `[1, 2, 3, 4, 5]` --- 5 candidates.
-   `model__alpha`: `np.logspace(-3, 3, 7)` --- 7 candidates.

The grid therefore contains:

5 * 7 = 35

parameter combinations. With 5-fold cross-validation, this requires:

35 * 5 = 175

cross-validation fits. The final refit adds one more, for 176 fits in
total.

**Best configuration found:** - Polynomial degree: `3` - Ridge alpha:
`100`

The selected configuration transforms the inputs using degree-3
polynomial features and applies L2 regularization through Ridge
Regression.

## Experiments and Results

### Baseline Ridge Regression vs. Polynomial Ridge Regression

The following results are from the experiment documented in the article.

  -----------------------------------------------------------------------
  Metric              Ridge (original features)      Polynomial Ridge ---
                                      --- Train                     Train
  ------------------- ------------------------- -------------------------
  MSE                          4,691,138,882.58          3,637,854,783.15

  RMSE                                68,491.89                 60,314.63

  R²                                     0.6456                    0.7252
  -----------------------------------------------------------------------

  Metric     Ridge (original features) --- Test   Polynomial Ridge --- Test
  -------- ------------------------------------ ---------------------------
  MSE                          4,802,973,340.87            3,868,546,638.14
  RMSE                                69,303.49                   62,197.64
  R²                                     0.6488                      0.7171

The Polynomial Ridge model performed better on both the training and
test sets in this experiment: - Its R² score increased. - Its MSE and
RMSE decreased. - The test-set improvement indicates that the additional
polynomial terms captured useful patterns that generalized to the
held-out test data.

These results do not mean that increasing polynomial degree always
improves performance. Higher degrees increase model flexibility and can
fit noise, so test performance may deteriorate when complexity becomes
excessive.

## Model Evaluation and Diagnostics

### Cross-validation

The selected degree-3 Ridge configuration was evaluated with 5-fold
cross-validation on the training data.

Fold R² scores:

``` text
[0.73814697, 0.66597575, 0.73573957, 0.66942438, 0.70969414]
```

Mean cross-validation R²:

``` text
0.703796161615945
```

The fold scores vary, showing that model performance depends to some
extent on which observations are included in each validation fold.
Investigating fold composition and score variation is a useful next
step.

### Actual vs. predicted values

An actual-versus-predicted plot compares observed target values with
model predictions. Points close to the diagonal reference line represent
more accurate predictions.

In this experiment, predictions became more dispersed at higher actual
house values. The model had greater difficulty predicting observations
near the upper end of the target range, including values around 500,000.

### Learning curve

The learning curve evaluates training and validation performance using
progressively larger portions of the training data.

The experiment used 10 training-size fractions, from 10% to 100%, with
5-fold cross-validation.

Observations: - The training score remained relatively stable around
0.72. - The validation score improved as more training observations were
used. - The validation curve began to approach a plateau toward the
end. - The training-validation gap became relatively small with more
data. - Variation in validation scores narrowed as training size
increased.

This suggests that additional training data helped generalization,
although improvements appeared to diminish as the curve approached a
plateau.

### Residual plot

A useful residual plot should show residuals scattered around zero
without a systematic pattern and with reasonably constant variance.

The observed residual plot showed a downward pattern: - More positive
residuals at lower predicted values suggested underprediction in that
region. - More negative residuals at higher predicted values suggested
overprediction in that region. - The spread changed across predicted
values, which may indicate heteroscedasticity. - Some observations had
relatively large errors.

These patterns suggest that the model still leaves systematic structure
unexplained.

### Q-Q plot

A Q-Q plot compares the distribution of residuals with a theoretical
normal distribution.

The residuals deviated from the reference line at both tails, while
following it more closely around the middle. This suggests departures
from normality and potentially heavier tails than a normal distribution.

Residual normality is not required for every predictive use of linear
regression, but it can matter for certain forms of statistical
inference.

## Key Observations

1.  **Polynomial features add flexibility.** They allow linear
    estimators to represent nonlinear relationships in the original
    input variables.
2.  **A higher degree is not automatically better.** Degree 1 was
    selected for ordinary Linear Regression, while degree 3 was selected
    for Ridge Regression in this search.
3.  **Regularization matters.** Ridge's L2 penalty can help control
    coefficient magnitude when polynomial transformations create many
    correlated features.
4.  **Model selection has a computational cost.** Adding hyperparameters
    and candidate values increases the number of parameter combinations
    and model fits.
5.  **Training performance is not enough.** The held-out test set and
    cross-validation provide evidence about generalization.
6.  **Diagnostics reveal issues that a single score cannot.** The plots
    showed prediction dispersion at higher target values, structured
    residuals, and departures from residual normality.
7.  **There is still room for improvement.** The model's results are
    better than the baseline Ridge model, but the diagnostics indicate
    that it does not capture every pattern in the data.

## Technologies

-   Python
-   Pandas
-   NumPy
-   Matplotlib
-   scikit-learn

## References

-   [Polynomial Regression: How Linear Models Learn Nonlinear
    Relationships --- Medium
    article](https://medium.com/@adedokunjuliusayobami/polynomial-regression-how-linear-models-learn-nonlinear-relationships-1430c7402199)
-   [scikit-learn:
    PolynomialFeatures](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html)
-   [scikit-learn:
    Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html)
-   [scikit-learn:
    GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
-   [scikit-learn:
    Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)

------------------------------------------------------------------------

**Author:** Adedokun Julius Ayobami

*Part of an ongoing machine learning learning journey focused on
understanding algorithms, their mathematical foundations,
implementation, evaluation, and practical limitations.*
