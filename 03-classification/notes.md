# 3. Machine Learning for Classification.

- 3.1 Churn prediction project
- 3.2 Data preparation
- 3.3 Setting up the validation framework
- 3.4 EDA
- 3.5 Feature importance: Churn rate and risk ratio
- 3.6 Feature importance: Mutual information
- 3.7 Feature importance: Correlation
- 3.8 One-hot encoding
- 3.9 Logistic regression
- 3.10 Training logistic regression with Scikit-Learn
- 3.11 Model interpretation
- 3.12 Using the model
- 3.13 Summary
- 3.14 Explore more

### 3.1 Churn prediction project

#### The problem of churn

Churn is when a customer stops using a service.
The idea is simple: for every customer, we compute a score between 0 and 1 - the probability that this customer is about to churn. Then the company can target the customers with high scores and try to retain them, for example by sending an email with discounts or special promotions.

#### Classification

To predict this score we use machine learning. The task is binary classification: we look at one customer and predict one of two possible outcomes. For the i-th customer, we want our model g to approximate the target y: g(xi) ≈ yi
In the formula,
yi is the model's prediction and belongs to {0,1}, with 0 being the negative value or no churning, and 1 the positive value or churning.

- 1 is the positive class: the customer churned
- 0 is the negative class: the customer stayed

### 3.2 Data preparation

This session covered data obtention and some procedures of data preparation.

#### Commands, functions, and methods:

- !wget - Linux shell command for downloading data
- pd.read.csv() - read csv files
- df.head() - take a look of the dataframe
- df.head().T - take a look of the transposed dataframe
- df.columns - retrieve column names of a dataframe
- df.columns.str.lower() - lowercase all the letters in the columns names of a dataframe
- df.columns.str.replace(' ', '\_') - replace the space separator in the columns names of a dataframe
- df.dtypes - retrieve data types of all series
- df.index - retrieve indices of a dataframe
- pd.to_numeric() - convert a series values to numerical values. The errors='coerce' argument allows making the transformation despite some encountered errors.
- df.fillna() - replace NAs with some value
- (df.x == "yes").astype(int) - convert x series of yes-no values to numerical values.

### 3.3 Setting up the validation framework

Before training anything, we split the data into train, validation and test sets using Scikit-Learn, and we put the target variable aside so it cannot leak into the features.

Splitting the dataset with Scikit-Learn.
Classes, functions, and methods:

- train_test_split - Scikit-Learn class for splitting a dataset into two parts. The test_size argument states how large the test set should be. The random_state argument sets a random seed for reproducibility purposes.
- df.reset_index(drop=True) - reset the indices of a dataframe and delete the previous ones.
- df.x.values - extract the values from x series
- del df['x'] - delete x series from a dataframe

### 3.4 Exploratory Data Analysis (EDA)

- Checking missing values
- Looking at the distribution of the target variable (churn)
- Looking at numerical and categorical variables

#### Functions and methods:

- df.isnull().sum() - returns the number of null values in the dataframe.
- df.x.value_counts() returns the number of values for each category in x series. The normalize=True argument retrieves the percentage of each category. In this project, the mean of churn is equal to the churn rate obtained with the value_counts method.
- round(x, y) - round an x number with y decimal places
- df[x].nunique() - returns the number of unique values in x series.

### 3.5 Feature importance: Churn rate and risk ratio

1. Churn rate: Difference between global mean of the target variable and mean of the target variable for categories of a feature. If this difference is greater than 0, it means that the category is less likely to churn, and if the difference is lower than 0, the group is more likely to churn. The larger differences are indicators that a variable is more important than others.
2. Risk ratio: Ratio between mean of the target variable for categories of a feature and global mean of the target variable. If this ratio is greater than 1, the category is more likely to churn, and if the ratio is lower than 1, the category is less likely to churn. It expresses the feature importance in relative terms.

#### Functions and methods:

- df.groupby('x').y.agg([mean()]) - returns a dataframe with mean of y series grouped by x series
- display(x) displays an output in the cell of a jupyter notebook.

### 3.6 Feature importance: Mutual information

Mutual information is a concept from information theory, which measures how much we can learn about one variable if we know the value of another. In this project, we can think of this as how much do we learn about churn if we have the information from a particular feature. So, it is a measure of the importance of a categorical variable.

#### Classes, functions, and methods:

- mutual_info_score(x, y) - Scikit-Learn class for calculating the mutual information between the x target variable and y feature.
- df[x].apply(y) - apply a y function to the x series of the df dataframe.
- df.sort_values(ascending=False).to_frame(name='x') - sort values in an ascending order and called the column as x.

### 3.7 Feature importance: Correlation

Correlation coefficient measures the degree of dependency between two variables. This value is negative if one variable grows while the other decreases, and it is positive if both variables increase. Depending on its size, the dependency between both variables could be low, moderate, or strong. It allows measuring the importance of numerical variables.

If r is correlation coefficient, then the correlation between two variables is:

- LOW when r is between [0, -0.2) or [0, 0.2)
- MEDIUM when r is between [-0.2, -0.5) or [0.2, 0.5)
- STRONG when r is between [-0.5, -1.0] or [0.5, 1.0]

Positive Correlation vs. Negative Correlation

- When r is positive, an increase in x will increase y.
- When r is negative, an increase in x will decrease y.
- When r is 0, a change in x does not affect y.

#### Functions and methods:

df[x].corrwith(y) - returns the correlation between x and y series. This is a function from pandas.
