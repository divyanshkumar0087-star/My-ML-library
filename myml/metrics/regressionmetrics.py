import numpy as np
def mean_absolute_error(y_t,y_p):#y_t=true values,y_p=predicted values
    m=y_t.shape[0]
    mae=0
    for i in range(m):
        mae+=abs(y_t[i]-y_p[i])

    mae=mae/m
    return mae

# y_true=np.array([10,20,30,40])
# y_pred=np.array([12,18,33,35])
# mae=mean_absolute_error(y_true,y_pred)
# print(mae)
def mean_squared_error(y_t,y_p):
    m=y_t.shape[0]
    mse=0
    for i in range(m):
        mse+=(y_p[i]-y_t[i])**2
    mse=mse/m
    return mse
#y_true=np.array([10,20,30,40])
#y_pred=np.array([12,18,33,35])
#mse=mean_squared_error(y_true,y_pred)
#print(mse)
def r2_score(y_t,y_p):##r2=1-s1/s2 where s1 is the sum of squared error and s2 is the sum of squares of the difference of actual values and the mean
    m=y_t.shape[0]
    s1=mean_squared_error(y_t,y_p)*m
    s2=0
    mean=np.mean(y_t)
    for i in range (m):
        s2+=(y_t[i]-mean)**2
    r2_score=1-s1/s2
    return r2_score
#print("r2_score:",r2_score(y_true,y_pred))
