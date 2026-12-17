import numpy as np

def accuracy_score(y_t,y_p):
    total_correct=np.sum(y_t==y_p)#it gives the sum of the total number of matching values between the array 1 and array 2
    m=y_t.shape[0]
    if m == 0:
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
    #sum0=0
    #sum1=0
    # correct_sum1=0
    # correct_sum0=0
    # for i in range(m):
    #     if y_t[i]==0:
    #         sum0+=1
    #         if y_p[i]==0:
    #             correct_sum0+=1

    #     else:
    #         sum1+=1
    #         if y_p[i]==1:
    #             correct_sum1+=1
    # if sum1==0:
    #     recall1=0
    # else:
    #     recall1=correct_sum1/sum1
    # if sum0==0:
    #     recall0=0
    # else:
    #     recall0=correct_sum0/sum0
   
    # Balanced_accuracy=(recall0+recall1)/2

    #classes,counts=np.unique(y_p,return_counts=True)
    classes_true,counts_true=np.unique(y_t,return_counts=True)
    recall=0
    #counts=np.zeros(len(classes))
    for i in range (len(classes_true)):
        class_actual=classes_true[i]
        index=np.where(y_t==class_actual)[0]#np.where returns a tuple
        actual_true=0
        sum=counts_true[i]
        for j in index:
             if(y_p[j]==class_actual):
                actual_true+=1
                
        recall+=actual_true/sum
    
        # if i in classes:
        #     index1=np.where(classes==i)
        #     count=counts[index1]
        #     sum=counts_true[index]
        #     recall+=count/sum
    c=len(classes_true)
    Balanced_accuracy=recall/c

    return Balanced_accuracy
#y_t=np.array([0,0,0,0,1,1])
#y_p=np.array([0,0,0,1,1,0])
# print("Balanced accuracy:",balanced_accuracy_score(y_t,y_p))

def f1_score(y_t,y_p,labels=None):#tp(total positive)=actual 1,predicted 1. fp(false positive)=actual 0,predicted 1. fn(false negative)=actual 1, predicted 0
                                #precision=tp/(tp+fp) , recall=tp/(tp+fn) ,f1=2*precision*recall/(precision+recall)
    if len(y_t)!=len(y_p):
        raise ValueError("y_t and Y_p should must have the same length")
    # tp=0
    # fn=0
    # fp=0
    # tn=0
    # m=y_t.shape[0]
    # for i in range(m):
    #     if y_t[i]==1:
    #         if y_p[i]==1:
    #             tp+=1
    #         else:
    #             fn+=1
    #     else:
    #         if y_p[i]==1:
    #             fp+=1
    #         else:
    #             tn+=1
    # if tp+fp==0:
    #      precision=0
    # else:
    #      precision=tp/(tp+fp)
    # if tp+fn==0:
    #      recall=0
    # else:
    #     recall=tp/(tp+fn)
    # if precision+recall==0:
    #      F1_score=0
    # else:
    #     F1_score=2*precision*recall/(precision+recall)
    # f1[i]=2*tp/(2tp+fp+fn)
    if labels is None:
     F1_score=[]
     classes_true,counts_true=np.unique(y_t,return_counts=True)
     F1_score=[]
     for i in range (len(classes_true)):
        tp=0
        fp=0
        tn=0
        fn=0
        class_actual=classes_true[i]
        index=np.where(y_t==class_actual)[0]
        index_not=np.where(y_t!=class_actual)[0]
        x=len(y_t)-len(index)

        for k in index_not:
             if y_p[k]==class_actual:
                  fp+=1
             else:
                  tn+=1
             

        for j in  index:
             if y_p[j]==class_actual:
                  tp+=1
             else :
                  fn+=1
        if (2*tp+fp+fn)!=0:
         F1_score.append(2*tp/(2*tp+fp+fn))
        else:
         F1_score.append(0)



    else:
       if not np.all(np.isin(y_p, labels)):#np.isin function checks that whether every element of y_p present in labels or not basically it gives an array containing true or false on the basis the element present at that index is present in labels or not and then np.all checks whether is true or not 
               raise ValueError("All predicted classes must be present in labels")
       if not np.all(np.isin(y_t, labels)):
                      raise ValueError("All predicted classes must be present in labels")
           # tp=0
       q=len(labels)
       F1_score=np.zeros(q)
       for i in range(len(labels)):
           value=labels[i]
           for j in range(len(y_t)):
               if y_t[j]==labels[i]:
                break
           if j==len(y_t):
               F1_score[i]=0
       classes_true,counts_true=np.unique(y_t,return_counts=True)
       for i in range (len(classes_true)):
                  tp=0
                  fp=0
                  tn=0
                  fn=0
                  class_actual=classes_true[i]
                  index=np.where(y_t==class_actual)[0]
                  index_insert=np.where(labels==class_actual)[0
                                                              ]
                  index_not=np.where(y_t!=class_actual)[0]
                  x=len(y_t)-len(index)
       
                  for k in index_not:
                       if y_p[k]==class_actual:
                            fp+=1
                       else:
                            tn+=1
       
       
                  for j in  index:
                       if y_p[j]==class_actual:
                            tp+=1
                       else :
                            fn+=1
                  if (2*tp+fp+fn)!=0:
                   F1_score[index_insert]=(2*tp/(2*tp+fp+fn))
                  else:
                   F1_score[index_insert]=(0)
       


    return F1_score
#f1_score1=f1_score(y_t,y_p)
#print(f1_score1)

def Macro_F1_score(y_t,y_p,labels=None):
    # f11=f1_score(y_t,y_p)
    # tp=0
    # fn=0
    # fp=0
    # tn=0
    # m=y_t.shape[0]
    # for i in range(m):
    #     if y_t[i]==1:
    #         if y_p[i]==1:
    #                 tp+=1
    #         else:
    #                 fn+=1
    #     else:
    #         if y_p[i]==1:
    #                 fp+=1
    #         else:
    #                 tn+=1
    # if tn+fn==0:
    #      precision0=0
    # else:
    #     precision0=tn/(tn+fn)
    # if tn+fp==0:
    #     recall0=0
    # else:
    #     recall0=tn/(tn+fp)
    # if precision0+recall0==0:
    #      f10=0
    # else:
    #     f10=2*precision0*recall0/(precision0+recall0)
    # macro_f1_score=(f11+f10)/2
    macro_f1_score=np.mean(f1_score(y_t,y_p,labels))
    return macro_f1_score
#predictions=Macro_F1_score(y_t,y_p)
#print(predictions)
# print("========== TEST 1: PERFECT PREDICTIONS ==========")

# y_t = np.array([0, 1, 0, 1, 0, 1])
# y_p = np.array([0, 1, 0, 1, 0, 1])

# print("Accuracy:", accuracy_score(y_t, y_p))
# print("Balanced Accuracy:", balanced_accuracy_score(y_t, y_p))
# print("F1 Score:", f1_score(y_t, y_p))
# print("Macro F1 Score:", Macro_F1_score(y_t, y_p))
# print("\n========== TEST 2: NO POSITIVE PREDICTIONS ==========")

# y_t = np.array([0, 0, 1, 1])
# y_p = np.array([0, 0, 0, 0])

# print("Accuracy:", accuracy_score(y_t, y_p))
# print("Balanced Accuracy:", balanced_accuracy_score(y_t, y_p))
# print("F1 Score:", f1_score(y_t, y_p))
# print("Macro F1 Score:", Macro_F1_score(y_t, y_p))
# y_t = np.array([0, 0, 1, 1, 2, 2])
# y_p = np.array([0, 1, 1, 1, 2, 0])

# print(balanced_accuracy_score(y_t, y_p))

# y_t = np.array([0, 0, 1, 1, 2, 2])
# y_p = np.array([0, 0, 0, 0, 0, 0])

# print(balanced_accuracy_score(y_t, y_p))

# y_t = np.array([0, 0, 1, 1])
# y_p = np.array([0, 1, 1, 1])

# print(balanced_accuracy_score(y_t, y_p))
# y_t = np.array([0, 0, 1, 1, 2, 2])
# y_p = np.array([0, 1, 1, 2, 0, 2])

# print(f1_score(y_t, y_p))
# y_t = np.array([0, 0, 1, 1, 2, 2])
# y_p = np.array([0, 1, 1, 2, 0, 2])
# labels = np.array([0, 1, 2, 3, 4])
 
# print(f1_score(y_t, y_p, labels))
# y_t = np.array([0, 0, 1, 1])
# y_p = np.array([0, 3, 1, 3])
# labels = np.array([0, 1, 2, 3])

# print(f1_score(y_t, y_p, labels))


# y_t = np.array([0, 0, 1, 1, 2, 2])
# y_p = np.array([0, 1, 1, 2, 0, 2])

# print(Macro_F1_score(y_t, y_p))

# y_t = np.array([0, 0, 0, 0, 1, 1, 2, 2])
# y_p = np.array([0, 0, 1, 0, 1, 0, 2, 1])

# print(Macro_F1_score(y_t, y_p))

# y_t = np.array([0, 0, 1, 1, 2, 2])
# y_p = np.array([0, 1, 1, 2, 0, 2])
# labels = np.array([0, 1, 2, 3, 4])

# print(Macro_F1_score(y_t, y_p, labels))

def confusion_matrix(y_true,y_pred,labels=None):
    if len(y_true)!=len(y_pred):
            raise ValueError("y_t and Y_p should must have the same length")
        # tp=0
    if labels is None:
        classes=np.unique(np.concatenate((y_true,y_pred)))
    else:
        if not np.all(np.isin(y_pred,labels)):
            raise ValueError("All predicted classes must be present in labels")
        if not np.all(np.isin(y_true,labels)):
                    raise ValueError("All predicted classes must be present in labels") 
        classes=np.asarray(labels)
    total_classes=len(classes)
    matrix=np.zeros((total_classes,total_classes))
    
    for i in range (len(y_true)):
        rows=np.where(classes==y_true[i])[0][0]
        column=np.where(classes==y_pred[i])[0][0]
        matrix[rows][column]+=1


    return matrix


# y_true = np.array([0, 0, 1, 1, 2, 2])
# y_pred = np.array([0, 1, 1, 2, 2, 0])

# print(confusion_matrix(y_true, y_pred))

# y_true = np.array([10, 10, 20, 20])
# y_pred = np.array([10, 20, 20, 10])

# print(confusion_matrix(y_true, y_pred))


# y_true = np.array([0, 0, 2, 2])
# y_pred = np.array([0, 1, 2, 1])

# print(confusion_matrix(y_true, y_pred))