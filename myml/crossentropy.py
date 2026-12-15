import numpy as np

def categorical_crossentropy(y_t,y_p):# it will give the loss for the multiclass logistic regression 
    log=np.log(y_p)#y_true will contain the data in one hot encoded form and Y_pred will contain the data in the form of probablities
    m=y_t.shape[0]
    total_loss=-np.sum(log*y_t)#* takes the dot product
    total_loss/=m
    return total_loss

# y_true = np.array([
#     [1, 0, 0],
#     [0, 1, 0],
#     [0, 0, 1]
# ])

# y_pred = np.array([
#     [0.8, 0.1, 0.1],
#     [0.2, 0.7, 0.1],
#     [0.1, 0.2, 0.7]
# ])

# print(categorical_crossentropy(y_true, y_pred))