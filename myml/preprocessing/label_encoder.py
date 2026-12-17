import numpy as np

class LabelEncoder:
    def __init__(self):
        self.classes_=None#classes_: store all unique categories
        self.mapping_= None# mapping_: Stores the category to number mapping

    def fit (self,X):
        self.classes_=list(dict.fromkeys(X))#the from keys function creates dictionary from all the elements and then list function creates the list from all the keys of the created dictionary
        #self.mapping_={value:i for i,value in enumerate(self.classes_)}#it just creates a dictionary which contains the keys as the elements of the list and numbers as the value.
        self.mapping_={}
        for i,value in enumerate(self.classes_):
            self.mapping_[value]=i
        return self

    def transform(self,X):
        if self.mapping_ is None:
            raise ValueError("Call fit () before transform()")

        # return [self.mapping_[value] for value in X]# it gives a list containing the values corresponding to the particular element of original list
        result=[]
        for value in X:
            if value not in self.mapping_:
                raise ValueError (f" unknown category:{value}")

            result.append(self.mapping_[value])
        return result

    def fit_transform(self,X):
        self.fit(X)
        result=self.transform(X)
        return result

    def inverse_transform(self,y):
        if self.mapping_ is None:
            raise ValueError("call fit before calling inverse transform")
        
        final=[]
        for i in y:
            if i not in self.mapping_.values():
                    raise ValueError (f" unknown category:{i}")
            final.append(self.classes_[i])

        return final

print(encoder.inverse_transform([2, 0, 1]))
print(encoder.inverse_transform([0, 1, 10]))
print(encoder.inverse_transform([-1, 0, 1]))