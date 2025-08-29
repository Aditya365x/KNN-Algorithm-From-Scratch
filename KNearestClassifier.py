import numpy as np
from scipy.spatial import KDTree

class Knn:

    def __init__(self,k=5, distance_metric ="euclidean",weighted =False,task ="classification",p=3):
        self.k = k
        self.distance_metric = distance_metric
        self.weighted = weighted
        self.task = task
        self.p = p
        self.X_train = None
        self.y_train = None
        self.tree = None

    def fit(self,X_train,y_train):
        self.X_train = np.array(X_train)
        self.y_train = np.array(y_train)
        # Build KDTree only for Euclidean distances (scipy KDTree doesn’t support Minkowski directly)
        if self.distance_metric == "euclidean":
            self.tree = KDTree(self.X_train)

    def predict(self,X_test):
        X_test = np.array(X_test)
        y_pred = []

        for x in X_test:
            if self.tree and self.distance_metric == "euclidean":
                dists, idxs = self.tree.query(x, k = self.k)
                if self.k == 1:
                    dists, idxs = [dists] ,[idxs]
                neighbors = list(zip(idxs,dists)) # type: ignore
            else:
                # calculate distance with each training point
                distances = []
                for j ,train_point in enumerate(self.X_train): # type: ignore   
                    #[(0, [1,2]), (1, [2,3]), (2, [3,4])]  j =0,1,2,.. and train_pont are the actual values

                    dist = self.calculate_distance(x, train_point)
                    distances.append((j,dist))
                    ##caluclating the distances between the train points taking each test point
                
                # pick k nearest
                neighbors = sorted(distances,key=lambda x: x[1])[ :self.k] 
                # sort in ascending order and pick the k closest neighbours
                ## neighbours is the sorted array of diatnces between X_test and X_train values

            # predict based on the task
            if self.task == 'classification':
                label = self.majority_vote(neighbors)
            else:
                label = self.regression_predict(neighbors)

            y_pred.append(label)
        return np.array(y_pred)


    def calculate_distance(self, pointA, pointB):
        if self.distance_metric == "euclidean":
            return np.linalg.norm(pointA - pointB)
        elif self.distance_metric == "manhattan":
            return np.sum(np.abs(pointA - pointB))
        elif self.distance_metric == "minkowski":
            return np.sum(np.abs(pointA - pointB) ** self.p) ** (1 / self.p)
        else:
            raise ValueError("Unknown distance metric")

    
    def majority_vote(self, neighbors): ## for classification
        votes = {}

        for idx, dist in neighbors:
            label = self.y_train[idx] # type: ignore #    labels are the target vales
            # self.y_train[idx] is the target value
            if self.weighted:
                weight = 1 / (dist + 1e-9)  # higher weight for closer neighbors
            else:
                weight = 1

            if label in votes:
                votes[label] += weight ### total weight of 1 or total votes for 0
            else:
                votes[label] = weight ### total weight of 1 or total votes for 0

        # find label with maximum votes
        best_label = None
        best_weight = -1
        for label, weight in votes.items():
            if weight > best_weight:
                best_label = label
                best_weight = weight

        return best_label
    
    def regression_predict(self, neighbors): ## for regression
        total_weight, weighted_sum = 0,0
        for idx, dist in neighbors:
            value = self.y_train[idx] # type: ignore
            if self.weighted:
                weight = 1/(dist + 1e-9)
            else:
                weight = 1
            
            weighted_sum += weight*value
            total_weight += weight
        return weighted_sum/total_weight  # donot remove the comments just correct the indentaion
