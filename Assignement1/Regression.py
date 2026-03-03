import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df=pd.read_csv("Data\house_price_dataset.csv")

y=df["House_Price"]             #Select a suitable target variable 
x=df.drop("House_Price",axis=1) #y=f(x)

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)#everytime we get same randomness ,Split data into training and testing sets
model=LinearRegression()        #Apply Linear Regression 
model.fit(x_train,y_train)

y_pred=model.predict(x_test)

mse = mean_squared_error(y_test, y_pred)#Mean Squared Error
print("Mean squared error:", mse)#101434798.505

r2 = r2_score(y_test, y_pred)#R² Score
print("R2 score:", r2)#we got r^2 as 0.99 so we say it is a good model and this results in model explains most variance in house prices.




