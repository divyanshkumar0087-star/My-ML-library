import numpy as np
def softmax(z):
    m,n=z.shape
    max_value=np.max(z,axis=1,keepdims=True)#it preserves it as an 2d array 
    z=z-max_value
    probability=np.zeros((m,n))
    denominator=[]
    probability=np.exp(z)
    
    denominator=np.sum(probability,axis=1,keepdims=True)
    probability=probability/denominator
    #for i in range(z.shape[0]):
     #   probability[i]/=denominator[i]
    # for i in range (m):
    #     d=0
    #     for j in range(n):
    #         d+=np.exp(z[i][j])
    #         probability[i][j]=np.exp(z[i][j])
    #     denominator.append(d)
    # for i in range (m):
    #     probability[i]/=denominator[i]
    return probability

import numpy as np

def categorical_crossentropy(y_t,y_p):# it will give the loss for the multiclass logistic regression 
    log=np.log(y_p)#y_true will contain the data in one hot encoded form and Y_pred will contain the data in the form of probablities
    m=y_t.shape[0]
    total_loss=-np.sum(log*y_t)#* takes the dot product
    total_loss/=m
    return total_loss


class MultiClassLogisticRegression:
    def __init__(self,n_iters=1000,learning_rate=0.01):
        self.learning_rate=learning_rate
        self.n_iters=n_iters
        self.weights=None
        self.bias=None
    def compute_cost(self,X,y_t,w,b):#Y_t=true, y_p=predicted
        z=np.dot(X,w)+b
        probability=softmax(z)
        loss=categorical_crossentropy(y_t,probability)
        return loss
    def compute_gradient(self,x,y,w,b):
        dz=0
        dw=0
        db=0
        n,k=w.shape
        m,n=x.shape
        z=np.dot(x,w)+b
        probability=softmax(z)
        dz=probability-y
        dz=dz/m
        dw=np.dot(x.transpose(),dz)
        # for i in range (k):
        #     for j in range(m):
        #         db[i]+=dz[j][i]
        db=np.sum(dz,axis=0)
        return dw,db


    
    def fit(self,x,y):#it will give us the updated weights and biases
        n_iters=self.n_iters
        learning_rate=self.learning_rate
        m,n=x.shape
        m,k=y.shape
        w=np.random.randn(n,k)*0.01#it initializes the weights of our model with small random values when we multiply it with 0.01 the initialized value become even larger
        b=np.zeros(k)#if we initialize all the weights equal to 0 then it prohibits the symmetry problem because if we initialize all the weights equal to zero then all the weights have identical gradient update 
        db=np.zeros(k)
        dw=np.zeros((n,k))

        for i in range (n_iters):
            dw,db=self.compute_gradient(x,y,w,b)
            w=w-learning_rate*dw
            b=b-learning_rate*db

        self.weights=w
        self.bias=b
        return self


    def predict(self,x):
        m,n=x.shape
        w=self.weights
        b=self.bias

        n,k=w.shape
        result=np.zeros((m,k))
        z=np.dot(x,w)+b
        probability=softmax(z)
        result=np.argmax(probability,axis=1)#straight forward returns the result
        return result



