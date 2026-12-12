from myml.preprocessing.polynomial_features import PolynomialFeatures
from myml.linearmodel.linear_regression import LinearRegression
import numpy as np

class PolynomialRegression:
    def __init__(self,degree=2,learning_rate=0.0005,n_iters=5000):
        self.poly=PolynomialFeatures(degree=degree)
        self.model=LinearRegression(learning_rate=learning_rate,n_iters=n_iters)

    def fit(self,X,y):
        X_poly=self.poly.fit_transform(X)
        self.model.fit(X_poly,y)
        return self

    def predict(self,X):
        X_poly=self.poly.transform(X)
        predictions=self.model.predict(X_poly)
        return predictions
    def fit_predict(self,X,y):
        self.fit(X,y)
        result=self.predict(X)
        return result
    