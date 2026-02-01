#In this project, you will visualize and predict house rent
#Importing necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

#Loading the dataset
data = pd.read_csv('housing_rent_data.csv')
print(data.head())
#Exploratory Data Analysis
print(data.info())
print(data.describe())
print(data.isnull().sum())
#Visualizing the distribution of rent prices
plt.figure(figsize=(10,6))
sns.histplot(data['Rent Price'], bins=30, kde=True)
plt.title('Distribution of Rent Prices')
plt.xlabel('Rent Price')
plt.ylabel('Frequency')
plt.show()
#Visualizing the relationship between area and rent price
plt.figure(figsize=(10,6))
sns.scatterplot(x='area_sqft', y='Rent Price', data=data)
plt.title('Area vs Rent Price')
plt.xlabel('Area (sqft)')
plt.ylabel('Rent Price')
plt.show()
#Data Preprocessing
data = data.dropna()  # Handling missing values by dropping
#Encoding categorical variables
data = pd.get_dummies(data, drop_first=True)
#Splitting the dataset into features and target variable
X = data.drop('Rent Price', axis=1)
y = data['Rent Price']
#Splitting into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#Model Building
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
model = LinearRegression()
model.fit(X_train, y_train)
#Making predictions
y_pred = model.predict(X_test)
#Evaluating the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
print(f'Mean Absolute Error: {mae}')
print(f'Mean Squared Error: {mse}')
print(f'Root Mean Squared Error: {rmse}')
#Visualizing the actual vs predicted rent prices
plt.figure(figsize=(10,6))
plt.scatter(y_test, y_pred)
plt.title('Actual vs Predicted Rent Prices')
plt.xlabel('Actual Rent Prices')
plt.ylabel('Predicted Rent Prices')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
plt.show()
#Conclusion
print("The model has been successfully built and evaluated. Further improvements can be made by tuning hyperparameters or using more complex models.")