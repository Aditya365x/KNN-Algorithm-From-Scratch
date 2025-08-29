import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder ## convert the non-numerical values to numerical values
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import accuracy_score
from KNearestClassifier import Knn
from sklearn.metrics import mean_squared_error, r2_score  # Use regression metrics

df = pd.read_csv('D:\ml3\KNN Algorithm\StudentsPerformance.csv')

## reading the data
df['gender'] = LabelEncoder().fit_transform(df['gender'])
df['race/ethnicity'] = LabelEncoder().fit_transform(df['race/ethnicity'])
df['parental level of education'] = LabelEncoder().fit_transform(df['parental level of education'])
df['lunch'] = LabelEncoder().fit_transform(df['lunch'])
df['test preparation course'] = LabelEncoder().fit_transform(df['test preparation course'])


# Features and target
X = df.drop(columns=['math score'])
y = df['math score']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

sklearn_knn  = KNeighborsRegressor(n_neighbors=17)
sklearn_knn.fit(X_train, y_train)


#make prediction
y_pred_sklearn = sklearn_knn.predict(X_test)

## calculate the accuracy

# Calculate regression metrics
mse = mean_squared_error(y_test, y_pred_sklearn)
r2 = r2_score(y_test, y_pred_sklearn)

print(f"Mean Squared Error of sklearn regressor: {mse}")
print(f"R-squared Scoreof sklearn regressor: {r2}")


Knn_HomeMade = Knn(k =17, distance_metric="euclidean",weighted=False,task="Regression",p=3)
Knn_HomeMade.fit(X_train, y_train)

y_Knn_HomeMade_pred = Knn_HomeMade.predict(X_test)

mse1 = mean_squared_error(y_test, y_Knn_HomeMade_pred)
r21 = r2_score(y_test, y_Knn_HomeMade_pred)

print(f"Mean Squared Error of homemade KNN: {mse1}")
print(f"R-squared Score of homemade KNN: {r21}")

Sklearn_weighted_knn = KNeighborsRegressor(n_neighbors=17,weights='distance')
Sklearn_weighted_knn.fit(X_train,y_train)
y_pred_Sklearn_weighted_Knn = Sklearn_weighted_knn.predict(X_test)

mse1 = mean_squared_error(y_test, y_pred_Sklearn_weighted_Knn)
r21 = r2_score(y_test, y_pred_Sklearn_weighted_Knn)

print(f"Mean Squared Error sk learn weighted: {mse1}")
print(f"R-squared Score sk learn weighted: {r21}")



Knn_HomeMade_weighted_regressor = Knn(k =17, distance_metric="euclidean",weighted=True,task="Regression",p=3)
Knn_HomeMade_weighted_regressor.fit(X_train, y_train)

y_Knn_HomeMade_weighted_pred = Knn_HomeMade_weighted_regressor.predict(X_test)

mse1 = mean_squared_error(y_test, y_Knn_HomeMade_weighted_pred)
r21 = r2_score(y_test, y_Knn_HomeMade_weighted_pred)

print(f"Mean Squared Error knn homemade regressor weighted: {mse1}")
print(f"R-squared Score knn homemade regressor weighted: {r21}")



########using the classifier data to see the KNN classification Results


print("   ")
print("   ")
print("   ")
df2 = pd.read_csv('D:\ml3\KNN Algorithm\ClassifierData.csv')
df2 = df2.drop(columns= ['id','Unnamed: 32'])

categorical_cols = ['diagnosis']
numerical_cols = []  # Initialize an empty list
for col in df2.columns:
    if col not in categorical_cols:
        numerical_cols.append(col)


df2['diagnosis']= LabelEncoder().fit_transform(df2['diagnosis'])
df2[numerical_cols] = StandardScaler().fit_transform(df2[numerical_cols])

X = df2.drop(columns=['diagnosis'])
y = df2['diagnosis']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.neighbors import KNeighborsClassifier
knn_sklearn_classifier = KNeighborsClassifier(n_neighbors=15)
knn_sklearn_classifier.fit(X_train,y_train)

y_pred_sklearn_classifier = knn_sklearn_classifier.predict(X_test)

accuracy = accuracy_score(y_test,y_pred_sklearn_classifier)
print(f"sklearn classifier {accuracy}")



Knn_HomeMade_classifier = Knn(k =17, distance_metric="minkowski",weighted=False,task="classification",p=3)
Knn_HomeMade_classifier.fit(X_train,y_train)
y_pred_Homemade_classifier = knn_sklearn_classifier.predict(X_test)
accuracy = accuracy_score(y_test,y_pred_Homemade_classifier)
print(f"Homemade classifier {accuracy}")

print("checking for weighted classifier")

knn_sklearn_classifier_weighted = KNeighborsClassifier(n_neighbors=15,weights='distance')
knn_sklearn_classifier_weighted.fit(X_train,y_train)
y_pred_sklearn_weighted = knn_sklearn_classifier_weighted.predict(X_test)
accuracy = accuracy_score(y_test,y_pred_sklearn_weighted)
print(f"sklearn  classifier weighted {accuracy}")


knn_Homemade_classifier_weighted = Knn(k =17, distance_metric="euclidean",weighted=True,task="classification",p=3)
knn_Homemade_classifier_weighted.fit(X_train,y_train)
y_pred_homemade_weighted_classifier = knn_Homemade_classifier_weighted.predict(X_test)
accuracy = accuracy_score(y_test,y_pred_homemade_weighted_classifier)
print(f"Homemade  classifier weighted {accuracy}")