import numpy as np

class MinMaxScaler:
    def __init__(self):
        self.min_= None
        self.max_= None

    def fit(self,X):
        # for i in range(X.shape(1)):
        #     self.min_.append(np.min(X[:,i]))
        #     self.max_.append(np.max(x[:.i])) 

        self.min_=np.min(X,axis=0)
        self.max_=np.max(X,axis=0)#since both the self.min and self.max can not be indexed so we have to use axis=0 because it finds the minimum of all the columns and gives the minimum in the form of an array
        
        return self

    def transform(self,X):
        X=X.copy()
        if self.min_ is None or self.max_ is None:
            raise ValueError ("Call fit() before calling transform()")
        difference=self.max_-self.min_
        difference[np.where(difference==0)]=1
            #difference[difference==0]=1
        X=(X-self.min_)/difference
        return X

    def fit_transform(self,X):
        self.fit(X)
        result=self.transform(X)

        return result