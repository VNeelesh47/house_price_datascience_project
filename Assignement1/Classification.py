import numpy as np
from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix , accuracy_score , precision_score , recall_score



df=read_csv("Data\house_price_dataset.csv")

median_price=df["House_Price"].median()
df["price_categoery"]=np.where(df["House_Price"]>median_price,1,0)

y=df["price_categoery"]
x=df.drop(["price_categoery","House_Price"],axis=1)


x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

model=DecisionTreeClassifier(max_depth=5,random_state=42)#Decision Tree
model.fit(x_train,y_train)

y_pred=model.predict(x_test)

cm = confusion_matrix(y_test, y_pred)#Confusion Matrix
print(f"Confusion Matrix:\n\t\t{cm[0]}\n\t\t{cm[1]}")

accuracy = accuracy_score(y_test, y_pred)#Accuracy 
print("Accuracy:", accuracy)

precision = precision_score(y_test, y_pred)#Precision 
recall = recall_score(y_test, y_pred)#Recall
print("Precision:", round(precision,4))
print("Recall:", round(recall,4))

'''
Explain model performance:
    The model does a job and gets it right most of the time, about 96 percent of the time. 
    This means that the model is good.When the model says the type, it is usually right, 
    and this is because the model is very precise,getting it right 93 percent of the time. 
    The model is also very good at this, and it can find all the houses that it can, doing so 99 percent of the time. 
    The model is really good and makes few mistakes.'''
