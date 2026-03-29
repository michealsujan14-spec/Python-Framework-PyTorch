import torch
from torch import gradient

# 1. design model(input,output,forward pass)
# 2. construct loss and optimizer
# 3. training loop
#       forward pass( predict and loss)SS
#       forward pass(gradient)
#       weight update

x = torch.tensor([1,2,3,4],dtype=torch.float32)
y = torch.tensor([2,4,6,8],dtype=torch.float32)

w = torch.tensor(0.0 ,dtype=torch.float32 ,requires_grad=True)

def forward(i):
    return w * i

def sme_loss(o, y_predict):
    return ((y_predict - o) ** 2).mean()

#forward(x) is act as y_predicted: 💡
y_predicted = forward(x)

print(f"prediction before training: f(5) = {forward(5):.3f}")

#Training
learning_rate = 0.01 #❤
n_iter = 100

for epoch in range(n_iter):
    y_predicted = forward(x)
    loss = sme_loss(y , y_predicted)

    loss.backward()  #gradient of loss :

    #Weight Update
    with torch.no_grad():
        w -= learning_rate * w.grad

    w.grad.zero_()

    if epoch % 10 == 0 :  #each 2 step of epoch loop
        print(f"epoch {epoch} : w = {forward(5):.3f} , loss = {loss:.3f}")

print(f"prediction after training: f(5) = {forward(5):.3f}")