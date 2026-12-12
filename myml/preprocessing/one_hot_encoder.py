import numpy as np

class OneHotEncoder:
    def __init__(self):
        self.classes_=None

    def fit(self,X):
        self.classes_=list(dict.fromkeys(X))
        return self

    def transform(self,X):
        if self.classes_ is None:
            raise ValueError ("Call fit() first then call transform()")

        result=[]
        for value in X:
            if value not in self.classes_:
                raise ValueError(f"Unknown String:{value}")

            row=[0]*len(self.classes_)#it creates a array having the same number of zeroes as number of different values
            index=self.classes_.index(value)#it finds the index at which the particular value is present
            row[index]=1
            result.append(row)  
        return np.array(result)

    def fit_transform(self,X):
        self.fit(X)
        result=self.transform(X)
        return result 
