# Everything & Then Some: Predicting Repeat Purchases

Machine Learning project 2026/2027, NOVA IMS, Group 28.

We predict whether a customer will make another purchase within 90 days of a recorded purchase.

**App:** https://ml-group28-repeat-purchase.streamlit.app/

## Group members

- Daniel da Cruz (20260560)
- Helena Miguéis (20260561)
- José Cabral (20260575)
- Vítor Gomes (20260636)

## Final model

Logistic regression with 24 features and a decision threshold of 0.45. Its mean F1 is 0.759 on five chronological validation folds with a 90-day gap, against 0.718 when always predicting a repeat purchase.

## Contents

| File or folder | Content |
|---|---|
| `Notebook nr1 - Group 28.ipynb` | Data exploration |
| `Notebook nr2 - Group 28.ipynb` | Cleaning and feature engineering |
| `Notebook nr3 - Group 28.ipynb` | Feature selection, models and Kaggle submissions |
| `Notebook nr4 - Group 28.ipynb` | Open-ended section: results by type of customer, and the app |
| `data/` | Original data and the files created by the notebooks |
| `app/` | Code and files of the Streamlit app |

## How to run

1. Install the packages: `pip install jupyter numpy pandas scipy matplotlib seaborn joblib streamlit scikit-learn==1.9.0`
2. Run the four notebooks in order, from 1 to 4. Notebooks 3 and 4 use files created by the earlier ones.

To open the app on your computer, run this from the main folder:

```
streamlit run app/app.py
```
