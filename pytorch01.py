import numpy as np

# 1. design model(input,output,forward pass)
# 2. construct loss and optimizer
# 3. training loop
#       forward pass( predict and loss)SS
#       forward pass(gradient)
#       weight update

x = np.array([1,2,3,4],dtype=np.float32)
y = np.array([2,4,6,8],dtype=np.float32)

w = 0.01

def forward(i):
    return w * i

def sme_loss(o, y_predict):
    return ((y_predict - o) ** 2).mean()

#gradient
#MSE
def gradient(x, y, y_predicted):
    return np.dot(2*x,y_predicted - y).mean()

#forward(x) is act as y_predicted: 💡
y_predicted = forward(x)

print(f"prediction before training: f(5) = {forward(5):.3f}")

#Training
learning_rate = 0.01 #❤
n_iter = 20

for epoch in range(n_iter):
    y_predicted = forward(x)
    loss = sme_loss(y , y_predicted)
    grad = gradient(x, y , y_predicted)

    #Weight Update
    w -= learning_rate * grad

    if epoch % 2 == 0 :  #each 2 step of epoch loop
        print(f"epoch {epoch} : w = {forward(5):.3f} , loss = {loss:.3f}")

print(f"prediction after training: f(5) = {forward(5):.3f}")