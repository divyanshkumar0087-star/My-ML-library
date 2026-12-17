import numpy as np
 
class StandardScaler:
    def __init__(self):
        self.mean_=None
        self.scale_=None

    def fit(self,X):
        self.mean_=np.mean(X,axis=0)
        self.scale_=np.std(X,axis=0)
        
        return self

    def transform(self,X):
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("Call fit() before you call transform()")
        X=X.copy()
        # for i in range(X.shape[0]):
        #     for j in range(X.shape[1]):
        #         X[i,j]-=self.mean_[j]

        # X=X/self.scale_        
        X=(X-self.mean_)/self.scale_
        return X

    def fit_transform(self,X):
        self.fit(X)
        result=self.transform(X)
        return result