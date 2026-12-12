import numpy as np

class PolynomialFeatures:
    def __init__(self,degree=2):
        self.degree=degree

    def fit(self,X):
        return self
    def transform(self,X):
        result=[]
        for i in range(1,self.degree+1):
            result.append(X**i)
        return np.concatenate(result,axis=1)##joins them column wise

    def fit_transform(self,X):
        self.fit(X)
        result=self.transform(X)
        return result