import numpy as np

class KMeans:#chutiya cheez
    def __init__(self,k=3,tol=0.001,n_iters=100):
        self.k=k
        self.tol=tol
        self.n_iters=n_iters

    def fit(self,x):#here x is x_train
       m,n=x.shape
       k=self.k
      
       restart1=0
       while restart1<20:
        restart=0
        while restart<20:#it will prevent any cluster from being empty
         self.centroid=np.zeros((k,n))
         indexes=np.random.choice(len(x),size=k,replace=False)##it allows us to choose random indexes from a array
         self.centroid=x[indexes]
         for h in range(self.n_iters):
          cluster=[[]for i in range(k)]#it creates a list of empty list
          temp=self.centroid.copy()
          for i in range(m):
            distance=[]#it is unnecessary variable
            d=np.zeros(k)
            for j in range (k):
               for e in range (n):
                  d[j]+=(x[i][e]-self.centroid[j][e])**2

            index=np.argmin(d)
            cluster[index].append(x[i])
          distance=np.zeros(k)
          count=0
          for i in range(k):
             if np.size(cluster[i])==0:
                count+=1
             else:
                continue
          if count>0:
             break
          for i in range (k):
            self.centroid[i]=np.mean(cluster[i],axis=0)
          for i in range (k):
            for j in range(n):
                distance[i]+=(self.centroid[i][j]-temp[i][j])**2
          distance=np.sqrt(distance)
          if  np.max(distance)<self.tol:
             break
         count=0
         for i in range(k):
            if (np.size(cluster[i])==0):
               count+=1
            else:
               continue
         if count==0:
            break
         else:
            restart+=1
            if restart==20:
               raise RuntimeError("could not initialize non empty clusters")
            continue
       
       
        cluster=[[]for i in range(k)]
        for i in range (m):
            d1=np.zeros(k)
            for j in range (k):
              for l in range (n):
                d1[j]+=(self.centroid[j][l]-x[i][l])**2
            d1=np.sqrt(d1)
            
            index=np.argmin(d1)
            cluster[index].append(x[i])
        count=0
        for i in range(k):
               if (np.size(cluster[i])==0):
                  count+=1
               else:
                  continue
        if count==0:
               break
        else:
               restart1+=1
               if restart1==20:
                  raise RuntimeError("could not initialize non empty clusters")
               continue
       self.cluster=cluster

            
       return self  



    def predict(self,x_test):
       centroid=self.centroid
       m,n=x_test.shape
       k=self.k
       Answer=[]
       cluster=[[] for i in range(k)]
       for i in range (m):
          distance=np.zeros(k)
          for j in range (k):
            for l in range (n):
                distance[j]+=(centroid[j][l]-x_test[i][l])**2
          index=np.argmin(distance)
          cluster[index].append(x_test[i])
          Answer.append(index)
       return Answer

         
# import numpy as np

# X = np.array([
#     [1, 2],
#     [2, 1],
#     [2, 3],
#     [3, 2],
#     [8, 9],
#     [9, 8],
#     [9, 10],
#     [10, 9],
#     [15, 16],
#     [16, 15],
#     [16, 17],
#     [17, 16]
# ])
# model = KMeans(k=3)
# model.fit(X)

# print("Centroids:")
# print(model.centroid)

# print("Predictions:")
# print(model.predict(X))      

# X_test = np.array([
#     [2, 2],
#     [9, 9],
#     [16, 16]
# ])

# print("this is the 2nd one",model.predict(X_test))