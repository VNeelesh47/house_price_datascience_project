import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def scatter_plot(x_axis,y_axis,x_axis_name,y_axis_name,plot_name):
    plt.figure()
    plt.xlabel(x_axis_name)
    plt.ylabel(y_axis_name)
    plt.title(plot_name)
    plt.scatter(x_axis,y_axis)
    plt.show()

df=pd.read_csv("Data\house_price_dataset.csv")

df_shape=df.shape
df_columns=list(df.columns)
# print(f"Shape of dataset:\n\t\tRows={df_shape[0]}\n\t\tcolumns{df_shape[1]}\nColumns in dataset:{df_columns}")


# df_features=df.info()
df_statistics=df.describe()
df_numerics=df.select_dtypes(include=["int64","Float64"])
# print(f"The data with numeric values are:\n{df_numerics}\nThe statistics of dataset is:\n{df_statistics}")


# print(df.isnull().sum()) Since there is no null values we ignore missing values


df_cat_val=df.select_dtypes(include="object")
# print(df_cat_val) All categories are encoded

# We do training with decision tree hence no need of normalisation and also this dataset does not vary all are in similar range only

#Preprocessing is necessary because null values, varying range, duplicates will affect the dataset,
# so fixing it will be good when doing the ML model by imporving data quality.


# The columns are in numeric so first we use scatter plots 
# Main goal is for HOUSE PRICE so we compare it with factors which affect it

# 1 scatter plot for Square_footage and House price:
# scatter_plot(x_axis=df["Lot_Size"],y_axis=df["House_Price"],x_axis_name="Lot Size",y_axis_name="House Price",plot_name="Scatter of Square_footage and House price")

# 2 scatter plot for year built and House price:
# scatter_plot(x_axis=df["Year_Built"],y_axis=df["House_Price"],x_axis_name="Year Built",y_axis_name="House Price",plot_name="Scatter of Year_Built and House price")

# 3 Box plot for Num Bathrooms and House price:
plt.figure()
df.boxplot(column="House_Price", by="Num_Bathrooms")
plt.xlabel("Number of Bathrooms")
plt.ylabel("House Price")
plt.show()
# 4 scatter plot for Neighborhood_Quality and House price:
# scatter_plot(x_axis=df["Neighborhood_Quality"],y_axis=df["House_Price"],x_axis_name="Neighborhood Quality",y_axis_name="House Price",plot_name="Scatter of Neighborhood Quality and House price")

# 5 Histograph of House_Price
# plt.figure()
# plt.hist(df["House_Price"],bins=10)
# plt.xlabel("House Prices")
# plt.ylabel("Frequency")
# plt.title("Distribution of House Prices")
# plt.show()

# 6 Correlation between these data 
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

#Using these graphs we found that house price highly dependent on square footage and Price distribution is fairly spread













