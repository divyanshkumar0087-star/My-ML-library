import numpy as np

class KNN:
    def __init__(self,k=3):
        self.k=k

    def fit (self,x,y):
        self.x=x#we are storing the original data because we will need this to calculate the while predicting
        self.y=y#it will also be used to find distance
        return self

    # def predict(self,x):
       
    #    m,n=self.x.shape
    #    predictions=[]
    #    for k in range (x.shape[0]): 
    #     distance =np.zeros(self.x.shape[0])
    #     for i in range (m):
    #         for j in range (n):
    #             distance[i]+=(self.x[i][j]-x[k][j])**2

        distance=np.sqrt(distance)
    #     r0=[]
    #     r1=[]
    #     for i in range (m):
    #         if self.y[i]==0:
    #             r0.append(distance[i])
    #         else:
    #             r1.append(distance[i])

    #     r0_sort=np.sort(r0)
    #     r1_sort=np.sort(r1)
    #     count0=0
    #     count1=0
    #     for i in range (self.k):
    #         if (r0_sort[0]<r1_sort[0]):
    #             count0+=1
    #             r0_sort=np.delete(r0_sort,0)
    #         elif(r0_sort[0]>r1_sort[0]):
    #             count1+=1
    #             r1_sort=np.delete(r1_sort,0)
    #         else
    #     if count0>count1:
    #         predictions.append[0]
    #     else :
    #         predictions.append[1]
    #    return predictions
    def predict(self,x):
            y=self.y
            m,n=self.x.shape
            predictions=[]
            for k in range (x.shape[0]): 
                distance =np.zeros(self.x.shape[0])
                for i in range (m):
                    for j in range (n):
                        distance[i]+=(self.x[i][j]-x[k][j])**2
        
                distance=np.sqrt(distance)
                indices=np.argsort(distance)
                distance=distance[indices]
        
                
                # d=np.zeros(self.k)
                # for i in range (k):
                #     d[i]=y[indices[i]]
                d=y[indices[:self.k]]#it automatically selects the first k indexes of the array
                classes,counts=np.unique(d,return_counts=True)
                index=np.argmax(counts)
                indexes=np.where(counts==counts[index])[0]#np.where returns a tuple so we have to access its first element so we are using [0] alongside it for accessing the first element
                possible_classes=classes[indexes]
                for i in range (self.k):
                     if d[i] in possible_classes:
                          predictions.append(d[i])
                          break
                     else:
                          continue 
                

                
                
                # count1=0
                # count0=0
                # for i in range (self.k):
                #     if y[indices[i]]==1:
                #          count1+=1
                #     else:
                #          count0+=1
                # if count1>count0:
                #      predictions.append(1)
                # elif count0>count1:
                #      predictions.append(0)
                # else:
                #      selected=indices[:self.k]
                #      labels=y[selected]
                #      d0=np.sort(distance[selected[labels==0]])
                #      d1=np.sort(distance[selected[labels==1]])
                #      for i in range (len(d0)):
                #           if d0[i]<d1[i]:
                #                predictions.append(0)
                #           elif d0[i]>d1[i]:
                #                predictions.append(1)
                #      else:#it is the else for the for loop it executes only when the loop finishes without break
                #           predictions.append(0)
                    #  for x in range (distance.shape[0]-1):
                    #       if distance[i]==distance[i+1]:
                    #            continue
                    #       if y[indices[i]]==1:
                    #            predictions.append(1)
                    #       else:
                    #            predictions.append(0)

            return predictions

# X_train = np.array([
#     [1, 1],
#     [2, 2],
#     [3, 3],
#     [6, 6],
#     [7, 7],
#     [8, 8]
# ])

# y_train = np.array([0, 0, 1, 1, 1, 0])

# X_test = np.array([
#     [2, 1],
#     [7, 6],
#     [4, 4]
# ])

# model = KNN(k=3)
# model.fit(X_train, y_train)

# print(model.predict(X_test))




# X_train = np.array([
#     [1, 1],
#     [2, 2],
#     [3, 3],
#     [6, 6],
#     [7, 7],
#     [8, 8]
# ])

# y_train = np.array([
#     "Gryffindor",
#     "Hufflepuff",
#     "Ravenclaw",
#     "Hufflepuff",
#     "Ravenclaw",
#     "Ravenclaw"
# ])

# X_test = np.array([
#     [2, 1],
#     [7, 6],
#     [4, 4]
# ])

# model = KNN(k=3)
# model.fit(X_train, y_train)

# predictions = model.predict(X_test)

# print(predictions)