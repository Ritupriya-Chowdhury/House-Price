# House Price
## EDA
### 1.1 Dataset
1. Dataset Link: [House Prices](https://www.kaggle.com/datasets/tanyachawla412/house-prices)
2. Dataset Size: rows -> 4548, columns -> 7
3. Columns: `Avg. Area Income`, `House Age`, `Number of Rooms`, `Number of Bedrooms`, `Area Population`, `Price`, `Address`

### 1.2 Data Cleaning
1. **Load the data**: Read `House_price.csv` into a pandas DataFrame and check its shape (4548 rows, 7 columns).
2. **Inspect the structure**: Use `df.info()` to check column data types and non-null counts. Six columns are `float64` and `Address` is a string.
3. **Check for duplicates**: `df.duplicated().sum()` returned 0, so no duplicate rows were found.
4. **Check for missing values**: `df.isnull().sum()` returned 0 for every column, so no imputation was needed.
5. **Summary statistics**: Use `df.describe()` to check the range, mean and spread of each numeric column.
6. **Fix data types and rounding**:
   - `Number of Rooms` and `Number of Bedrooms` were rounded to the nearest whole number and converted to integer (`round().astype(int)`), because these are counts.
   - `House Age` was rounded to 1 decimal place (it stays `float64`).
   - `Area Population` was rounded and converted to integer, because it is a head count.
7. **Check for invalid records**: Rows where `Number of Bedrooms` was greater than `Number of Rooms` would be logically impossible. After rounding, 0 such rows were found. The filter (`Bedrooms <= Rooms`) was still applied and the index was reset, but no rows were removed (4548 rows).
8. **Check the Address column**:
   - `Address` has 4548 unique values, so every row is different. It works like an ID and gives no pattern a model can learn.
   - Sample addresses were checked and a regex was used to extract a new `State` column from the two-letter code before the ZIP code.
   - One row (`55454 M`) had no valid state, so it was dropped (4548 -> 4547 rows).
   - The result has 62 unique state codes. These include military and territory codes such as AP, AA, AE, PW, GU and VI.
9. **Drop unnecessary columns**: `Address` and `State` were removed.
   - `Address` is unique for every row and so carries no predictive value.
   - `State` was only extracted to test whether location affects price. The state-wise mean price ranges from about 1.14M (HI) to about 1.35M (TX), a max/min ratio of 1.175. With only about 70 houses per state, this gap is expected from random variation.
10. **Cleaned dataset (before outlier handling)**: 4547 rows and 6 columns (`Avg. Area Income`, `House Age`, `Number of Rooms`, `Number of Bedrooms`, `Area Population`, `Price`).

### 1.3 Exploratory Data Analysis (EDA)
. **Top 10 states by average price** (bar plot): Compared average house price across states before `State` was dropped. The differences between states were small.
2. **Number of houses per state** (bar plot): Checked how many houses each state has. Counts were roughly even except for the military codes (AP, AA, AE), which have more (about 150 each).
3. **Max/min state mean ratio**: Calculated the highest (TX, about 1,345,007) and lowest (HI, about 1,144,226) state mean price. The ratio is 1.175, which confirms that location has little effect on price.
4. **Price distribution** (histogram with KDE and box plot): Showed the shape and spread of `Price`.
   - The most common price range is about 1.0 to 1.5 million.
5. **Average price by house age group** (bar chart): `House Age` was binned into groups (`<4`, `4-5`, `5-6`, `6-7`, `7-8`, `8+`) with `pd.cut`.
   - Newer houses are not more expensive. Average price rises in every group, from about 0.88 million for houses under 4 years to about 1.02M (4-5), 1.16M (5-6), 1.34M (6-7), 1.45M (7-8) and about 1.62 million for houses aged 8 years or more.
6. **Distributions of bedrooms, rooms and house age** (count plots for bedrooms and rooms, histogram with KDE for house age):
   - Most houses have 3 to 4 bedrooms.
   - Most houses have 6 to 7 rooms.
   - The house age histogram is roughly bell-shaped. The typical house age is 5 to 7 years, with the peak around 5.5 to 6.5 years.
7. **Income vs population** (scatter plot): There is no clear relationship between `Avg. Area Income` and `Area Population`. High-income areas are not necessarily larger in population.
8. **Income vs price** (regression plot): There is a clear positive trend. Higher area income goes with higher price, though the spread of points shows income is not the only factor.
9. **Price by rooms and bedrooms** (box plots):
   - Median price rises steadily with the number of rooms, from about 1.0 million at 4 rooms to about 2.0 million at 10 rooms.
   - The number of bedrooms has only a weak effect, because the price distributions overlap heavily.
10. **Rooms vs bedrooms** (crosstab heatmap): The two are positively but loosely related. 5 and 6 bedrooms only occur in houses with 7 or more rooms, but each room count includes several bedroom counts.
11. **Correlation heatmap:** The numeric columns were selected with `select_dtypes`, and `corr()` was plotted as a heatmap. `Avg. Area Income` has the strongest correlation with Price (0.64), followed by `House Age` (0.43), `Area Population` (0.41) and `Number of Rooms` (0.33). `Number of Bedrooms` is the weakest (0.18). No feature is negatively correlated with Price. The features are almost uncorrelated with each other (near 0, for example income vs population is -0.0075), except `Number of Rooms` and `Number of Bedrooms` (0.49), which is below the 0.7 warning level, so multicollinearity is not a serious problem.

### 1.4 Outlier Handling
1. **Detect outliers (IQR rule)**: For each numeric column, the lower and upper bounds were calculated as `Q1 - 1.5 * IQR` and `Q3 + 1.5 * IQR`. A summary table was built with the bounds, min, max, outlier count and outlier percentage.

   | Column | Lower Bound | Upper Bound | Outliers | Outlier % |
   |---|---|---|---|---|
   | `Avg. Area Income` | 39,978.54 | 97,327.57 | 28 | 0.62 |
   | `House Age` | 3.20 | 8.80 | 14 | 0.31 |
   | `Number of Rooms` | 3.00 | 11.00 | 0 | 0.00 |
   | `Number of Bedrooms` | 1.50 | 5.50 | 563 | 12.38 |
   | `Area Population` | 9,235.25 | 63,073.25 | 27 | 0.59 |
   | `Price` | 288,176.11 | 2,180,301.06 | 36 | 0.79 |

2. **Visualize outliers**: Box plots were drawn for all six numeric columns.
3. **Remove outliers**: Rows outside the IQR bounds were removed from `Avg. Area Income`, `Area Population` and `Price`, one column after another, into a new DataFrame `df_clean` (4547 -> 4458 rows, about 2% of rows removed). `House Age` and `Number of Rooms` were left unchanged because they have very few or no outliers. `Number of Bedrooms` was left unchanged too: its 563 flagged rows are valid houses with 6 bedrooms, since bedrooms is a small discrete count and not a measurement error.
4. **Check the effect of outlier removal**: A baseline Linear Regression model was trained on both datasets with the same 80/20 train/test split (`random_state=42`) and no feature scaling.

   | Dataset | R² | MAE |
   |---|---|---|
   | With outliers (`df`) | 0.9052 | 85,333 |
   | Without outliers (`df_clean`) | 0.9056 | 84,978 |

   The difference is negligible, so outliers have little effect on this dataset. The cleaned data (`df_clean`) is used for modeling.

