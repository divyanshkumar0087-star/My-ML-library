from myml.crossentropy import categorical_crossentropy
from myml.softmax import softmax
import numpy as np

class LogisticRegression:
    def __init__(self,learning_rate=0.01,n_iters=1000):
        self.learning_rate=learning_rate
        self.n_iters=n_iters

        self.weights=None
        self.bias=None
    def sigmoid(self,z):
        return 1/(1+np.exp(-z))
    def compute_cost(self,X,y,w,b):
        m,n=X.shape
        cost=0
        for i in range(m):
          f=np.dot(X[i],w)+b
          g=1/(1+np.exp(-f))
          cost+=-y[i]*np.log(g)-(1-y[i])*np.log(1-g)
        cost=cost/m
        return cost
    def compute_gradient(self,X,y,w,b):
        m,n=X.shape
        n_iters=self.n_iters
        dw=np.zeros(n)
        db=0
        for i in range (m):
            f=np.dot(X[i],w)+b
            g=1/(1+np.exp(-f))
            error=g-y[i]
            dw+=error*X[i]
            db+=error
        dw/=m
        db/=m
        return dw,db
    def gradient_descent(self,X,y,w,b):
        n_iters=self.n_iters
        learning_rate=self.learning_rate
        for i in range (n_iters):
            dw,db=self.compute_gradient(X,y,w,b)
            w-=learning_rate*dw
            b-=learning_rate*db

        return w,b
    def fit(self,X,y):
        m,n=X.shape
        w=np.zeros(n)
        b=0
        self.weights,self.bias=self.gradient_descent(X,y,w,b)
        return self
    
    def predict(self,X):
        w=self.weights
        b=self.bias
        m,n=X.shape
        p=np.zeros(m)
        for i in range (m):
            z=np.dot(X[i],w)+b
            f=self.sigmoid(z)
            if f>=0.5:
                p[i]=1
            else:
                p[i]=0
        return p

