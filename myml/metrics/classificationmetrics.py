import numpy as np

def accuracy_score(y_t,y_p):
    total_correct=np.sum(y_t==y_p)#it gives the sum of the total number of matching values between the array 1 and array 2
    m=y_t.shape[0]
    if m is 0:
         raise ValueError ("input arrays kyu dal rhe ho bhai")
    else:
        accuracy_score=total_correct/m
    return accuracy_score

# y_t=np.array([0,1,1,0,1])
# y_p=np.array([0,1,0,0,1])
# a_s=accuracy_score(y_t,y_p)
# print(a_s)
def balanced_accuracy_score(y_t,y_p):#BA=(recall0+recall1)/2 where recall correctly  predicted output of that class /actual samples of that class
    m=y_t.shape[0]
    sum0=0
    sum1=0
    correct_sum1=0
    correct_sum0=0
    for i in range(m):
        if y_t[i]==0:
            sum0+=1
            if y_p[i]==0:
                correct_sum0+=1

        else:
            sum1+=1
            if y_p[i]==1:
                correct_sum1+=1
    if sum1==0:
        recall1=0
    else:
        recall1=correct_sum1/sum1
    if sum0==0:
        recall0=0
    else:
        recall0=correct_sum0/sum0
   
    Balanced_accuracy=(recall0+recall1)/2
    return Balanced_accuracy
y_t=np.array([0,0,0,0,1,1])
y_p=np.array([0,0,0,1,1,0])
# print("Balanced accuracy:",balanced_accuracy_score(y_t,y_p))

def f1_score(y_t,y_p):#tp(total positive)=actual 1,predicted 1. fp(false positive)=actual 0,predicted 1. fn(false negative)=actual 1, predicted 0
                                #precision=tp/(tp+fp) , recall=tp/(tp+fn) ,f1=2*precision*recall/(precision+recall)
    tp=0
    fn=0
    fp=0
    tn=0
    m=y_t.shape[0]
    for i in range(m):
        if y_t[i]==1:
            if y_p[i]==1:
                tp+=1
            else:
                fn+=1
        else:
            if y_p[i]==1:
                fp+=1
            else:
                tn+=1
    if tp+fp==0:
         precision=0
    else:
         precision=tp/(tp+fp)
    if tp+fn==0:
         recall=0
    else:
        recall=tp/(tp+fn)
    if precision+recall==0:
         F1_score=0
    else:
        F1_score=2*precision*recall/(precision+recall)
    return F1_score
#f1_score1=f1_score(y_t,y_p)
#print(f1_score1)

def Macro_F1_score(y_t,y_p):
    f11=f1_score(y_t,y_p)
    tp=0
    fn=0
    fp=0
    tn=0
    m=y_t.shape[0]
    for i in range(m):
        if y_t[i]==1:
            if y_p[i]==1:
                    tp+=1
            else:
                    fn+=1
        else:
            if y_p[i]==1:
                    fp+=1
            else:
                    tn+=1
    if tn+fn==0:
         precision0=0
    else:
        precision0=tn/(tn+fn)
    if tn+fp==0:
        recall0=0
    else:
        recall0=tn/(tn+fp)
    if precision0+recall0==0:
         f10=0
    else:
        f10=2*precision0*recall0/(precision0+recall0)
    macro_f1_score=(f11+f10)/2
    return macro_f1_score
#predictions=Macro_F1_score(y_t,y_p)
#print(predictions)
print("========== TEST 1: PERFECT PREDICTIONS ==========")

y_t = np.array([0, 1, 0, 1, 0, 1])
y_p = np.array([0, 1, 0, 1, 0, 1])

print("Accuracy:", accuracy_score(y_t, y_p))
print("Balanced Accuracy:", balanced_accuracy_score(y_t, y_p))
print("F1 Score:", f1_score(y_t, y_p))
print("Macro F1 Score:", Macro_F1_score(y_t, y_p))
print("\n========== TEST 2: NO POSITIVE PREDICTIONS ==========")

y_t = np.array([0, 0, 1, 1])
y_p = np.array([0, 0, 0, 0])

print("Accuracy:", accuracy_score(y_t, y_p))
print("Balanced Accuracy:", balanced_accuracy_score(y_t, y_p))
print("F1 Score:", f1_score(y_t, y_p))
print("Macro F1 Score:", Macro_F1_score(y_t, y_p))