import numpy as np
class SimpleImputer:#class is a blueprint and actual thing is called objects.so here SimpleImputer is the class
    def __init__(self,strategy="mean"):#it automatically executes when you create an object of the class# here self refers to the object being initialized  and strategy receives the strategy provided by the user the default value of the strategy is mean.
        if strategy not in ("mean","median"):
            raise ValueError("invalid strategy")
        self.statistics_=None#it stores the value after the computation 
        self.strategy=strategy


    def fit(self,X):
        for i in range(X.shape[1]):
            if np.all(np.isnan(X[:,i]))==True:#or the another way of writing is that np.all(np.isnan(X[:,i])):#because np.all already returns true or false
                raise ValueError ("atleast enter a element inside every column")
        if self.strategy=="mean":
            self.statistics_=np.nanmean(X,axis=0)#axis 0 refers to column elements mean

        elif self.strategy=="median":
            self.statistics_=np.nanmedian(X,axis=0)

        return self#we are just returning the variable self so that we can now assign it to another defined variable otherwise there is no requirement of doing this

    def transform (self,X):
        X=X.copy()
        if self.statistics_ is None:
            raise ValueError ("Is not you have anything to put inside")
        for i in range (X.shape[1]):
            X[np.isnan(X[:,i]),i]=self.statistics_[i]#finds the null element in the column and assigns a value to it

        return X

    def fit_transform(self,X):
        self.fit(X)#self refers to object currently calling the method
        result=self.transform(X)#One method can call another method of the same object using self
        return result
