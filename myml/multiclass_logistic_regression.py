from myml.crossentropy import categorical_crossentropy
from myml.softmax import softmax
import numpy as np


class MultiClassLogisticRegression:
    def __init__(self,n_iters=1000,learning_rate=0.01):
        self.learning_rate=learning_rate
        self.n_iters=n_iters
        self.weights=None
        self.bias=None
    def compute_cost(self,X,y_t,w,b):#Y_t=true, y_p=predicted
        z=np.dot(X,w)+b
        probability=softmax(z)
        
        loss=categorical_crossentropy(probability,y_t)
        return loss
    def compute_gradient(self,)