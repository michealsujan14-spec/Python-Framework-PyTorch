import torch

x = torch.empty(2 , 2 ,3)
print(x)

# print(x.size())
# print(y.shape)
# print(x.dtype)

# x = torch.tensor([ 5, 5, 2] , requires_grad = True)
x = torch.rand( 2 , 4 )
y = torch.rand( 2 , 4 )

z = torch.add(x , y)
print(z)

