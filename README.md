# Waiter Tips Prediction

Predict how much tip (in dollars) a waiter will receive, using **Linear Regression** from scikit-learn.

## 1. Introduction

After a meal, deciding on the tip is not always easy. The amount depends on things like the bill size, the number of guests, the day, and whether it is lunch or dinner. This project uses the classic restaurant `tips.csv` dataset (244 records) to train a machine learning model that predicts the tip from those factors, and shows which factors matter most.

**Dataset columns**

| Column | Description |
|---|---|
| `total_bill` | Total bill in dollars, including tax |
| `tip` | Tip given to the waiter in dollars (**target**) |
| `sex` | Gender of the person paying |
| `smoker` | Whether the party included smokers |
| `day` | Day of the week |
| `time` | Lunch or Dinner |
| `size` | Number of people |

Dataset source: https://raw.githubusercontent.com/amankharwal/Website-data/master/tips.csv

## 2. Project files

| File | Purpose |
|---|---|
| `waiter_tips_prediction.ipynb` | The full project notebook |
| `tips.csv` | Local copy of the dataset (used if there is no internet) |
| `results.txt` | Saved accuracy and prediction result |
| `README.md` | This file |

## 3. Getting started & how to run

### Option A (recommended): Anaconda Web App

This runs in the cloud, so no local installation or terminal commands are required.

1. Open your web browser and go to **[anaconda.com/app](https://anaconda.com/app)**.
2. Sign in or launch your Anaconda web environment.
3. Upload `waiter_tips_prediction.ipynb` and `tips.csv` into your working directory.
4. Open the notebook and **run all cells in order, top to bottom**, so libraries, variables and the trained model load properly.
5. To test a custom bill, change the values in the final prediction cell:
   ```python
   # Features format: [total_bill, sex, smoker, day, time, size]
   # sex:    Female=0, Male=1
   # smoker: No=0, Yes=1
   # day:    Thur=0, Fri=1, Sat=2, Sun=3
   # time:   Lunch=0, Dinner=1
   features = np.array([[24.50, 1, 0, 0, 1, 4]])
   print(model.predict(features))
   ```

### Option B: Terminal (local installation)

Requires Python 3.9+.

```bash
# 1. Get the project
git clone <your-repository-url>
cd <your-repository-folder>

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install the libraries
pip install pandas numpy scikit-learn plotly notebook

# 4. Start Jupyter and open the notebook
jupyter notebook waiter_tips_prediction.ipynb
```

Then choose **Run → Run All Cells**.

## 4. Libraries and why they are used

| Library / function | Why |
|---|---|
| `pandas` (`read_csv`, `map`, `describe`) | Load the data, check it, and convert text columns to numbers |
| `numpy` (`np.array`) | Build the feature set for a prediction |
| `plotly.express` (`scatter()`, `pie()`) | Interactive charts to see how features relate to the tip |
| `sklearn.model_selection.train_test_split` | Hold back 20% of the data to test the model on records it has not seen |
| `sklearn.linear_model.LinearRegression` | The model: it learns how much each feature adds to the tip |
| `model.fit()`, `model.score()`, `model.predict()` | Train, measure accuracy (R²), and predict a tip |
| `sklearn.metrics` (`mean_absolute_error`, `mean_squared_error`) | Show the typical error in dollars |

## 5. Steps and output examples

**Step 1: Load and check the data**

```
Shape: (244, 7)
Missing values: 0
```

Summary statistics: average bill $19.79, average tip $3.00, tips range from $1.00 to $10.00, party size from 1 to 6.

**Step 2: Visualize the relationships**

- `px.scatter(...)` of `total_bill` vs `tip` shows a clear upward trend: larger bills get larger tips (correlation 0.68).
- `px.pie(...)` charts show the share of records by day, sex, smoker and time.

> Run the notebook and save screenshots of these charts into an `images/` folder if you want to display them here, for example `![Scatter plot](images/scatter.png)`.

**Step 3: Encode text columns as numbers**

| Column | Mapping |
|---|---|
| sex | Female=0, Male=1 |
| smoker | No=0, Yes=1 |
| day | Thur=0, Fri=1, Sat=2, Sun=3 |
| time | Lunch=0, Dinner=1 |

**Step 4: Split the data**

```
Train: (195, 6)  Test: (49, 6)
```

80% for training, 20% for testing, `random_state=42` so results are repeatable.

**Step 5: Train the model**

```python
model = LinearRegression()
model.fit(X_train, y_train)
```

**Step 6: Evaluate**

```
R2 on training data: 0.4565
R2 on test data (accuracy): 0.4429
Mean absolute error: $0.67
Root mean squared error: $0.83

Coefficients:
  total_bill  +0.0944
  sex         +0.0246
  smoker      -0.1812
  day         +0.0638
  time        -0.1931
  size        +0.2319
  intercept   +0.6643
```

**Step 7: Predict for the given example**

Features `[24.50, 1, 0, 0, 1, 4]` (a $24.50 bill, male, non-smoker, Thursday, dinner, party of 4):

```
Predicted tip: $3.74
```

## 6. Results

| Metric | Value |
|---|---|
| Accuracy (R² score on test data) | **0.4429 (about 44%)** |
| R² on training data | 0.4565 |
| Mean absolute error | $0.67 |
| Example prediction | **$3.74** |

**How to read this:** the model explains about 44% of the variation in tips. On average its prediction is off by about $0.67. Training and test scores are close (0.457 vs 0.443), so the model is not overfitting.

**What affects the tip most:** the bill amount and party size push the tip up (each extra dollar of bill adds about 9 cents, each extra guest about 23 cents). The other features have small effects. The rest of the variation comes from things not in the data, such as service quality.

## 7. Why Linear Regression?

- The target (`tip`) is a continuous number, so this is a regression problem.
- The scatter plot shows a roughly straight-line relationship between bill and tip.
- The dataset is small (244 rows), and a simple model is less likely to overfit.
- The coefficients are easy to read, so we can explain how each feature affects the tip.

Limits: the accuracy is moderate because human tipping behaviour is hard to predict. Possible improvements are trying other models (for example Random Forest) or predicting tip percentage instead of dollars.
