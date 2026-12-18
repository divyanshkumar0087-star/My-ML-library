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

def categorical_crossentropy(y_t,y_p,class_weights=None):# it will give the loss for the multiclass logistic regression 
    #y_true will contain the data in one hot encoded form and Y_pred will contain the data in the form of probablities
    m=y_t.shape[0]
    if class_weights is not None:
        y_t=y_t*class_weights#* takes the dot product
    total_loss=0
    # m,n=np.shape(y_p)
    # log =np.zeros((m,n))
    # for i in range (m):
    #     for j in range (n):
    #         if y_p[i][j]==0:
    #             log[i][j]=0
    #         else:
    #             log[i][j]=np.log(y_p[i][j])
    y_p = np.clip(y_p, 1e-15, 1.0)#it clips the array between (array ,minimum, maximum)
    log = np.log(y_p)
    total_loss=-np.sum(log*y_t)#*takes the dot product
    total_loss/=m
    return total_loss


class MultiClassLogisticRegression:
    def __init__(self,n_iters=1000,learning_rate=0.01,lambda_=0.01):
        self.learning_rate=learning_rate
        self.n_iters=n_iters
        self.lambda_=lambda_
        self.weights=None
        self.bias=None
    def compute_cost(self,X,y_t,w,b,class_weights=None):#Y_t=true, y_p=predicted
        lambda_=self.lambda_
        z=np.dot(X,w)+b
        probability=softmax(z)
        loss=categorical_crossentropy(y_t,probability,class_weights)
        lambda_loss=0
        m,n=X.shape
        r,s=w.shape
        for i in range(r):
            for j in range (s):
                lambda_loss+=(w[i][j])**2
        lambda_loss=(lambda_/(2*m))*lambda_loss
        loss=loss+lambda_loss
        return loss
    
    def compute_gradient(self,x,y,w,b,class_weights=None):
        if class_weights is not None:
            sample_weights=np.dot(y,class_weights)
        else :
            sample_weights=np.ones(len(y))
        lambda_=self.lambda_
        dz=0
        dw=0
        db=0
        n,k=w.shape
        m,n=x.shape
        z=np.dot(x,w)+b
        probability=softmax(z)
        dz=(probability-y)*sample_weights[:,np.newaxis]#np.newaxis allows us to multiply row wise or column wise depending on the position of colon and np.newaxis currently it allows us to multiply row wise it means the shape will be rows=number of rows in y and the cols will be 1
        dz=dz/m
        dw=np.dot(x.transpose(),dz)+(lambda_/m)*w
        # for i in range (k):
        #     for j in range(m):
        #         db[i]+=dz[j][i]
        db=np.sum(dz,axis=0)
        return dw,db


    
    def fit(self,x,y,class_weights=None):#it will give us the updated weights and biases
        n_iters=self.n_iters
        lambda_=self.lambda_
        learning_rate=self.learning_rate
        m,n=x.shape
        m,k=y.shape
        w=np.random.randn(n,k)*0.01#it initializes the weights of our model with small random values when we multiply it with 0.01 the initialized value become even larger
        b=np.zeros(k)#if we initialize all the weights equal to 0 then it prohibits the symmetry problem because if we initialize all the weights equal to zero then all the weights have identical gradient update 
        db=np.zeros(k)
        dw=np.zeros((n,k))
        self.loss_history = []
        for i in range (n_iters):
            dw,db=self.compute_gradient(x,y,w,b,class_weights)
            w=w-learning_rate*dw
            b=b-learning_rate*db
            loss = self.compute_cost(x, y, w, b, class_weights)
            self.loss_history.append(loss)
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

# # ==========================================
# # TEST 1: UNWEIGHTED GRADIENT
# # # ==========================================

# # 1. Create sample features
# X = np.array([
#     [1, 2],
#     [2, 1],
#     [3, 2],
#     [1, 3]
# ])

# # 2. One-hot encoded target values
# y = np.array([
#     [1, 0, 0],
#     [0, 1, 0],
#     [0, 0, 1],
#     [1, 0, 0]
# ])

# # 3. Initialize weights and bias
# W = np.array([
#     [0.1, 0.2, 0.3],
#     [0.2, 0.1, 0.2]
# ])

# b = np.array([0.1, 0.2, 0.1])

# # 4. Initialize model
# model = MultiClassLogisticRegression()

# # 5. Calculate gradients without class weights
# dw, db = model.compute_gradient(X, y, W, b)

# # ==========================================
# # DISPLAY RESULTS
# # ==========================================

# print("========== TEST 1: UNWEIGHTED GRADIENT ==========")

# print("\nWeight gradient (dw):")
# print(dw)

# print("\nBias gradient (db):")
# print(db)

# print("\nShapes:")
# print("dw:", dw.shape)
# print("db:", db.shape)

# # ==========================================
# # VALIDATION
# # ==========================================

# assert dw.shape == (2, 3)
# assert db.shape == (3,)

# assert np.all(np.isfinite(dw))
# assert np.all(np.isfinite(db))

# print("\nAll basic checks passed!")




# m = X.shape[0]

# z = np.dot(X, W) + b
# probability = softmax(z)

# dz = (probability - y) / m

# expected_dw = np.dot(X.T, dz) + (model.lambda_ / m) * W
# expected_db = np.sum(dz, axis=0)

# print("Expected dw:")
# print(expected_dw)

# print("\nExpected db:")
# print(expected_db)

# print("\nWeight gradient correct:",
#       np.allclose(dw, expected_dw))

# print("Bias gradient correct:",
#       np.allclose(db, expected_db))



# # ==========================================
# # TEST 3: WEIGHTED GRADIENT
# # ==========================================

# class_weights = np.array([1.0, 2.0, 3.0])

# dw_weighted, db_weighted = model.compute_gradient(
#     X, y, W, b, class_weights
# )

# print("Class weights:", class_weights)

# print("\nSample weights:")
# print(np.dot(y, class_weights))

# print("\nWeighted dw:")
# print(dw_weighted)

# print("\nWeighted db:")
# print(db_weighted)

# print("\nShapes:")
# print("dw:", dw_weighted.shape)
# print("db:", db_weighted.shape)

# assert dw_weighted.shape == (2, 3)
# assert db_weighted.shape == (3,)

# assert np.all(np.isfinite(dw_weighted))
# assert np.all(np.isfinite(db_weighted))

# print("\nAll weighted gradient checks passed!")



# # ==========================================
# # TEST 4: INDEPENDENT WEIGHTED VERIFICATION
# # ==========================================

# m = X.shape[0]

# z = np.dot(X, W) + b
# probability = softmax(z)

# sample_weights = np.dot(y, class_weights)

# dz = (probability - y) * sample_weights[:, np.newaxis]
# dz = dz / m

# expected_dw_weighted = (
#     np.dot(X.T, dz) + (model.lambda_ / m) * W
# )

# expected_db_weighted = np.sum(dz, axis=0)

# print("Expected weighted dw:")
# print(expected_dw_weighted)

# print("\nExpected weighted db:")
# print(expected_db_weighted)

# print("\nWeight gradient correct:",
#       np.allclose(dw_weighted, expected_dw_weighted))

# print("Bias gradient correct:",
#       np.allclose(db_weighted, expected_db_weighted))




#import numpy as np
#from myml.crossentropy import categorical_crossentropy

# ==========================================
# TEST DATA
# ==========================================

# y_true = np.array([
#     [1, 0, 0],
#     [0, 1, 0],
#     [0, 0, 1],
#     [1, 0, 0]
# ])

# y_pred = np.array([
#     [0.7, 0.2, 0.1],
#     [0.2, 0.6, 0.2],
#     [0.1, 0.3, 0.6],
#     [0.8, 0.1, 0.1]
# ])

# class_weights = np.array([1.0, 2.0, 3.0])

# # ==========================================
# # TEST 5A: UNWEIGHTED LOSS
# # ==========================================

# loss = categorical_crossentropy(y_true, y_pred)

# expected_loss = -np.sum(
#     y_true * np.log(y_pred)
# ) / len(y_true)

# print("Unweighted loss:", loss)
# print("Expected loss:", expected_loss)

# print("Unweighted loss correct:",
#       np.isclose(loss, expected_loss))

# # ==========================================
# # TEST 5B: WEIGHTED LOSS
# # ==========================================

# weighted_loss = categorical_crossentropy(
#     y_true, y_pred, class_weights
# )

# weighted_expected_loss = -np.sum(
#     y_true * class_weights * np.log(y_pred)
# ) / len(y_true)

# print("\nWeighted loss:", weighted_loss)
# print("Expected weighted loss:", weighted_expected_loss)

# print("Weighted loss correct:",
#       np.isclose(weighted_loss, weighted_expected_loss))

# # ==========================================
# # TEST 5C: NUMERICAL STABILITY
# # ==========================================

# y_pred_zero = np.array([
#     [0.0, 0.5, 0.5],
#     [0.2, 0.0, 0.8],
#     [0.3, 0.3, 0.4],
#     [0.8, 0.1, 0.1]
# ])

# stable_loss = categorical_crossentropy(y_true, y_pred_zero)

# print("\nLoss with zero probabilities:", stable_loss)

# assert np.isfinite(stable_loss)

# print("\nAll cross-entropy tests passed!")


