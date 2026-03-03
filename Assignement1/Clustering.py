from pandas import read_csv
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

df=read_csv("Data\house_price_dataset.csv")

features=df.drop("House_Price",axis=1)
scaler=StandardScaler()                        #Kmeans needs scaling
scaled_feature=scaler.fit_transform(features)

y = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(scaled_feature)
    y.append(kmeans.inertia_)

plt.figure()
plt.plot(range(1, 11), y)
plt.xlabel("Number of Clusters")
plt.title("Elbow Method")
plt.show()


kmeans = KMeans(n_clusters=3, random_state=42)#Apply K-Means Clustering
clusters = kmeans.fit_predict(scaled_feature)#Select optimal number of clusters
df["Cluster"] = clusters


plt.figure()#Visualize clusters 
plt.scatter(df["Square_Footage"], df["House_Price"], c=df["Cluster"])
plt.xlabel("Square Footage")
plt.ylabel("House Price")
plt.title("Clusters Visualization")
plt.show()


print(df.groupby("Cluster").mean())
''' Interpret cluster behavior:
        Cluster 0 represents affordable  houses.
        Cluster 1 represents mid-range residential properties.
        Cluster 2 represents premium  houses.'''