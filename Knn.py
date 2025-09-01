naive bayes 

#Naive Bayes
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

df=sns.load_dataset('titanic')
df=df[['survived','pclass','sibsp','age','fare','parch','embarked']]

imputer=SimpleImputer(strategy='median')
df[['age','fare']]=imputer.fit_transform(df[['age','fare']])

df['embarked'].fillna(df['embarked'].mode()[0],inplace=True)
df['embarked']=LabelEncoder().fit_transform(df['embarked'])

X=df.drop('survived',axis=1)
y=df['survived']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
classifier=GaussianNB()
classifier.fit(X_train,y_train)
y_pred=classifier.predict(X_test)

cm=confusion_matrix(y_test,y_pred)
acc=accuracy_score(y_test,y_pred)
print(f"Acuuracy:{acc:.2f} \n")
print("Confusion Matrix:\n", cm)

plt.figure(figsize=(6,4))
sns.heatmap(cm,annot=True,cmap='Blues')
plt.show()


knn

#KNN Classifier
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


url="https://archive.ics.uci.edu/ml/machine-learning-databases/glass/glass.data"
#df=pd.read('glass.csv')
cols=["Id", "RI", "Na", "Mg", "Al", "Si", "K", "Ca", "Ba", "Fe", "Type"]
df=pd.read_csv(url,names=cols)
df.drop("Id",axis=1,inplace=True)
X=df.drop('Type',axis=1)
y=df['Type']
X_scaled=StandardScaler().fit_transform(X)
X_train,X_test,y_train,y_test=train_test_split(X_scaled,y,test_size=0.3,random_state=48)


knneuc=KNeighborsClassifier(n_neighbors=3,metric='euclidean')
knneuc.fit(X_train, y_train)
y_pred_euc = knneuc.predict(X_test)
#ac=accuracy_score(y_test,y_pred_euc)
print("Euclidean Accuracy:", accuracy_score(y_test, y_pred_euc))

knnm=KNeighborsClassifier(n_neighbors=3,metric='manhattan')
knnm.fit(X_train, y_train)
y_pred_m= knnm.predict(X_test)
print("Euclidean Accuracy:", accuracy_score(y_test, y_pred_m))

cm_custom_euclidean = confusion_matrix(y_test, y_pred_euc)
cm_custom_manhattan = confusion_matrix(y_test, y_pred_m)

# Plotting the confusion matrix for Custom Euclidean distance
plt.figure(figsize=(6, 4))
sns.heatmap(cm_custom_euclidean, annot=True, cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix Heatmap (Euclidean Distance)')
plt.show()

# Plotting the confusion matrix for Custom Manhattan distance
plt.figure(figsize=(6, 4))
sns.heatmap(cm_custom_manhattan, annot=True, cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix Heatmap (Manhattan Distance)')
plt.show()


kmeans

#KMeans Clustering
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris

df=load_iris().data
k=3
km=KMeans(n_clusters=k,random_state=0)
labels=km.fit_predict(df)
centroids=km.cluster_centers_
print("Labels: ",labels)
print("\nCentroids:,",centroids)
plt.scatter(df[:, 0],df[:, 1], c=labels, cmap='viridis')
plt.scatter(centroids[:,0],centroids[:,1],marker='x',color='red',s=200)
plt.show()
