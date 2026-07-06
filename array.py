import numpy as np
x=np.array([
    [1.0,2.0],
    [3.0,4.0]
])
wq=0.3
wk=0.4
wv=0.5
Q=x*wq
K=x*wk
V=x*wv
Scores=np.dot(Q,K.T)
print(Scores)
def softmax(z):
    exp_z=np.exp(z-np.max(z,axis=-1,keepdims=True))
    return exp_z/np.sum(exp_z,axis=-1,keepdims=True)
accuracy_weight=softmax(Scores)
print(accuracy_weight)
Output=np.dot(accuracy_weight,V)
print(Output)
