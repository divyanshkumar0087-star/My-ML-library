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
    
    