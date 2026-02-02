import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-x))

def relu(x):
    return np.maximum(0,x)

def tahn(x):
    return (np.exp(x)-np.exp(-x))/(np.exp(x)+np.exp(-x))

def init_network():
    net = {}
    net['W1'] = np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
    net['b1'] = np.array([0.1, 0.2, 0.3])
    net['W2'] = np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]])
    net['b2'] = np.array([0.1,0.2])
    return net

def forward(net,X):
    W1=net['W1']
    b1=net['b1']
    W2=net['W2']
    b2=net['b2']
    a1=np.dot(X,W1)+b1 #注意内积是讲求顺序的
    z1=sigmoid(a1)
    a2=np.dot(z1,W2)+b2
    z2=sigmoid(a2)
    return z2

network=init_network()
X = np.array([1, 0.4])
y=forward(network,X)
print(y)
