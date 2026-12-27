# customer-churn-prediction
## Problem
## Data
## Cleaning
## Method
## Results

A machine learning project that predicts which telecom customers are likely to leave the company (churn), and what factors are linked to leaving.

I built this as the second project in my data analysis portfolio. The first project was a regression (house price prediction). This one is a **classification** problem.

## The problem

A telecom company loses customers every month. Finding a new customer is more expensive than keeping an existing one, so the company wants to know **who is about to leave** and **why**, to offer them something before they go.

My goal was to:

1. Explore the data and find patterns in who leaves.
2. Build a model that predicts churn.
3. Evaluate it properly, because the data is imbalanced and accuracy alone is misleading.

## Dataset

**Telco Customer Churn** (IBM sample dataset, available on Kaggle).

- 7,043 customers and 21 columns
- Each row is one customer: demographics, the services they use, contract type, payment method, monthly charges, tenure (months with the company)
- Target column: `Churn` (Yes = the customer left, No = the customer stayed)
- Only about **26.5%** of the customers churned, so the data is **imbalanced**

The dataset is not included in this repository. Download it from Kaggle (search "Telco Customer Churn") and put the CSV file in a folder called `data/`, named `dataset.csv`.

## What I did

1. **Loaded and checked the data.** The `TotalCharges` column was stored as text because 11 rows had a blank value. I converted it to numbers and filled these 11 missing values with 0 (they are brand new customers who have not been charged yet).
2. **Explored the data (EDA).** I looked at the churn rate, compared averages between customers who left and who stayed, and compared churn across contract types and internet services.
3. **Prepared the data.** I removed the customer ID (it carries no information), converted `Churn` into 0/1, and used one-hot encoding for the text columns.
4. **Split the data** into 80% training and 20% test, using stratification so both sets keep the same churn percentage.
5. **Trained three models** and compared them using the confusion matrix, precision and recall (not just accuracy).

## Results

All results are on the test set (1,409 customers, 374 of whom really left).

| Model | Accuracy | Recall (churn) | Precision (churn) | Leavers missed |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.81 | 0.56 | 0.66 | 164 |
| Random forest | 0.79 | 0.51 | 0.64 | 184 |
| Logistic regression, balanced class weights | 0.74 | **0.79** | 0.50 | **79** |

**Main findings about the models**

- The random forest did **not** beat the simple baseline on this dataset. A more complex model is not automatically a better one.
- The baseline has good accuracy, but it only finds 56% of the customers who leave. This is because most customers stay, so the model learns mostly from them.
- Using `class_weight="balanced"` makes the model care more about the rare group. It finds **79%** of the leavers and misses only half as many as before.
- The price is more false alarms (precision drops from 0.66 to 0.50) and lower accuracy. For a churn problem this can be a good trade: a retention offer sent to someone who would have stayed usually costs little, while losing a customer costs a lot. If the offers are expensive, the baseline might be the better choice.

## What I learned about customers who churn

- **New customers are at risk.** Customers who left had a much lower tenure than those who stayed.
- **Customers who left pay more per month** on average.
- **Fiber optic customers** have both the highest average price and the highest churn rate among internet service types. In the model, fiber optic pushes the prediction toward churn.
- **Contract type matters a lot.** A two-year contract is the strongest feature pushing toward staying.
- The model also flagged **electronic check payment** and **paperless billing** as linked to churn.

**Important:** these are patterns in the data, not proven causes. The dataset has no information about customer satisfaction, so reasons such as "customers are unhappy with the fiber price or quality, or with the payment method" are only hypotheses that the company should investigate.

## Suggestions for the company

1. Encourage customers to move from month-to-month to one- or two-year contracts.
2. Investigate the fiber optic service (price, quality, or both) to find out why its customers leave more.
3. Look more closely at customers who pay by electronic check or use paperless billing.
4. Pay special attention to customers in their first months.

## Limitations

- The dataset is a sample dataset of a fictional telecom company, so the results may not match a real company.
- I used a single train/test split. Cross-validation would give a more reliable estimate.
- I did not tune the models' settings (hyperparameters).
- The coefficients of logistic regression show association, not cause, and numeric columns (tenure, charges) are on a different scale than the 0/1 columns, so they are not directly comparable.

## How to run

1. Clone this repository.
2. Create a virtual environment and install the libraries:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Download the dataset (see above) and put it in `data/dataset.csv`.
4. Open `churn_analysis.ipynb` and run all the cells from top to bottom.

## Tools

Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, Jupyter Notebook (VS Code)

## Possible next steps

- Cross-validation and hyperparameter tuning
- Try gradient boosting models (for example XGBoost)
- Choose the decision threshold using the real cost of a retention offer and the value of a customer
- Scale the numeric features before comparing coefficients
