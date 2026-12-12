import numpy as np

class LinearRegression:
    def __init__(self,learning_rate=0.01,n_iters=1000):
        self.learning_rate=learning_rate
        self.n_iters=n_iters

        self.weights=None
        self.bias=None

    def fit(self,X,y):
        self.weights=np.zeros(X.shape[1])
        self.bias=0
        n_samples=X.shape[0]
        for _ in range (self.n_iters):##it can also be written as for i in range (self.n_iters)
            y_predicted=np.dot(X,self.weights)+self.bias
            error=(y_predicted-y)
            dw=(2/n_samples)*np.dot(X.transpose(),error)
            db=(2/n_samples)*np.sum(error)
            self.weights=self.weights-self.learning_rate*dw
            self.bias-=self.learning_rate*db

    # def fit(self,X,y):
    #     self.weights=np.zeros(X.shape[1])
    #     y_predicted=[0]*len(y)
    #     error=np.zeros(X.shape[0])
    #     n_samples=X.shape[0]
    #     for _ in range (self.n_iters):
    #      for i in range(X.shape[0]):
    #          y_predicted[i]=np.dot(self.weights,X[i])+self.bias
    #          error[i]=y_predicted[i]-y[i]
    #      dw=np.zeroes(X.shape[1])
    #      db=0
    #      for i in range(X.shape[0]):
    #          dw+=(2/n_samples)*(error[i]*X[i])
    #          db+=(2/n_samples)*error[i]
    #      self.weights[i]=self.weights[i]-self.learning_rate*dw
    #      self.bias-=self.learning_rate*db
    def predict(self,X):
        return np.dot(X,self.weights)+self.bias

    def fit_predictd(self,X,y):
        self.fit(X,y)
        result=self.predict(X)
        return result