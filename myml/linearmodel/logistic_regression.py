import numpy as np

class LogisticRegression:
    def __init__(self,learning_rate=0.01,n_iters=1000):
        self.learning_rate=learning_rate
        self.n_iters=n_iters

        self.weights=None
        self.bias=None
    def sigmoid(self,z):
        return 1/(1+np.exp(-z))
    