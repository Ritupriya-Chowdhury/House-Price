# House Price Analysis and Prediction
Data cleaning, exploratory data analysis (EDA) and price prediction on a house price dataset, done in a Jupyter notebook with pandas, NumPy, Matplotlib, Seaborn and scikit-learn. The final model is deployed as a Streamlit app.

**Live app:** [usahousepricesytem.streamlit.app](https://usahousepricesytem.streamlit.app/)

## Dataset

- Source: [House Prices on Kaggle](https://www.kaggle.com/datasets/tanyachawla412/house-prices)
- Size: 4548 rows and 7 columns (4545 rows and 6 columns after cleaning)

| Column | Description |
|---|---|
| `Avg. Area Income` | Average income of the area |
| `House Age` | Age of the house in years |
| `Number of Rooms` | Total number of rooms |
| `Number of Bedrooms` | Number of bedrooms |
| `Area Population` | Population of the area |
| `Price` | House price (target) |
| `Address` | House address (dropped during cleaning) |

## Project Files

- `House_price.ipynb`: notebook with the cleaning, EDA and modeling code
- `House_price.csv`: dataset (download it from the Kaggle link above)
- `house_price_model.pkl`: saved final model (Ridge Regression pipeline)
- `Methodology.md`: step-by-step description of the cleaning, EDA and modeling

## Workflow

1. **Data cleaning**
   - Checked for duplicates and missing values (none found)
   - Converted rooms, bedrooms and house age to integers
   - Removed 2 rows where bedrooms exceeded rooms
   - Extracted `State` from `Address`, removed 1 row with no valid state
   - Dropped `Address` and `State` because they add no predictive value
2. **EDA**
   - Price distribution, price by house age, and price by state
   - Distributions of bedrooms, rooms and house age
   - Income vs population and income vs price
   - Price by rooms and bedrooms, and rooms vs bedrooms heatmap
   - Correlation heatmap
3. **Outlier detection and handling**
   - Detected outliers in all numeric columns with the IQR rule and plotted box plots
   - Removed outliers from `Avg. Area Income`, `Area Population` and `Price` (4547 -> 4458 rows, about 2%)
   - Kept `House Age`, `Number of Rooms` and `Number of Bedrooms` unchanged (few or no outliers, or valid discrete values)
4. **Modeling**
   - 80/20 train/test split (`random_state=42`) on the cleaned data, with the five numeric features
   - Trained Linear Regression, Ridge Regression (alpha chosen with `RidgeCV`) and Random Forest (tuned with `RandomizedSearchCV`)
   - Compared train and test metrics (R², MAE, MSE, RMSE) to check for overfitting
   - Refitted the final Ridge pipeline on all cleaned data and saved it as `house_price_model.pkl`
5. **Deployment**
   - The model is served in a Streamlit app: [usahousepricesytem.streamlit.app](https://usahousepricesytem.streamlit.app/)


## Key Findings

- The most common house price is about 1.0 to 1.5 million.
- Location (state) has little effect on price. The highest (TX) and lowest (HI) state means differ by a ratio of only 1.175.
- Higher area income goes with higher price. It has the strongest correlation with price (0.64).
- Number of rooms affects price more than number of bedrooms.
- Newer houses are not more expensive. Average price rises with house age, from about 0.88 million for houses under 4 years to about 1.62 million for houses aged 8 years or more.
- Area income and area population show no clear relationship.
- Outliers have little effect on the model. A baseline Linear Regression gives R² = 0.9052 (MAE 85,333) with outliers and R² = 0.9056 (MAE 84,978) without.
- Linear models work best. Random Forest overfits (train R² 0.9826 vs test R² 0.8762).

## Model Results

| Model | Train R² | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|
| Linear Regression | 0.9023 | 0.9056 | 84,978 | 103,580 |
| Ridge Regression (final) | 0.9023 | 0.9056 | 84,977 | 103,575 |
| Random Forest | 0.9826 | 0.8762 | 95,974 | 118,609 |

Ridge Regression was chosen as the final model: it matches Linear Regression, generalizes well, and is more stable because of regularization.


## Requirements

- Python 3
- pandas, numpy, matplotlib, seaborn
- Jupyter Notebook

```bash
pip install pandas numpy matplotlib seaborn notebook
```

## How to Run

1. Download `House_price.csv` from the Kaggle link and place it in the same folder as the notebook.
2. Start Jupyter: `jupyter notebook`
3. Open `House_price.ipynb` and run all cells.

Or try the model directly in the [live app](https://usahousepricesytem.streamlit.app/).

## Project Status

Completed. The full pipeline is done: data cleaning, EDA, outlier handling, model training and comparison, and deployment as a Streamlit app.
