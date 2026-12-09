import torch
import numpy as np
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.Linear = nn.Linear(1,1)
    def forward(self, x):
        return self.Linear(x)

#CNN's Convolutional Neural Network



def traii():
    x = torch.tensor([[1.], [2.], [3.]])
    y = torch.tensor([[2.], [4.], [6.]])

    model = MyModel()
    loss_f = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)
    for epoch in range(100):
        optimizer.zero_grad()
        yp = model(x)
        loss = loss_f(yp, y)
        loss.backward()
        optimizer.step()
        print(f"Epoch{epoch+1},w: {model.Linear.weight}, b: {model.Linear.bias} Loss: {loss.item()}")

    


def createtensor():
    x = torch.tensor([1,2,3,4,5])
    print(x)

def create2d():
    y = torch.tensor([[1,2],[3,4]])
    print(y)

def zero():
    o = torch.zeros(3,4)
    print(o)

def ones():
    a = torch.ones(4,3)
    print(a)

def numpytensor():
    a = np.array([1,2,3])
    at = torch.from_numpy(a)
    #Here the address/memory location of a and at are the same, so any changes in any one of them will lead to changes in both

def er():
    x = torch.tensor([1.,4.,8.])
    y = torch.tensor([2.,8.,16.])
    #1. here . represents that 1 is floating and not integer, neural networks works only on floats not integers
    w = torch.tensor(1.0, requires_grad=True) #requires_grad makes sure that pytorch remembers this value for future reference, makes sure that it is a learnable value
    b = torch.tensor(0.0, requires_grad=True)

    y_pred = w*x+b

    loss = ((y_pred-y)**2).mean()
    print("Predicted values:", y_pred)
    print("Actual values", y)
    print("Loss", loss)
    loss.backward()#Asks pytorch starting from this loss how much did each learnable value contribute to it, the answers are gradients and sores them in .grad
    print(w.grad)#if the value is -ve means the parameter value should be increased in order to minimize the error

    #new_value = old_value - (learn_Rate*gradient)
    learning_Rate = 0.1 #mostly
    with torch.no_grad():
        w-= learning_Rate*w.grad
    w.grad.zero_() #Clears old mistakes
    print("After update: w:", w.item())

def twotimes():
    x = torch.tensor([1.,2.,3.,4.])
    yt = torch.tensor([2.,4.,6.,8.])

    w = torch.tensor(0.0, requires_grad=True)

    lr = 0.1
    epochs = 10

    for epoch in range(epochs):
        #step 1 prediction
        ypr = x*w
        #step 2 loss
        loss = ((ypr-yt)**2).mean()
        loss.backward()
        with torch.no_grad():  
            w-=lr*w.grad
        w.grad.zero_()
        print(f"Epoch{epoch+1}: w:{w.item()}: loss:{loss.item()}")

def threexplusone():
    lr = 0.05
    epochs = 200
    x = torch.tensor([1.,2.,3.,4.,5.])
    yt = torch.tensor([4.,7.,10.,13.,16])
    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)

    for epoch in range(epochs):
        #step 1 predict
        ypr = w*x+b
        #step 2 loss
        loss = ((ypr-yt)**2).mean()
        loss.backward()
        with torch.no_grad():
            w-=lr*w.grad
            b-=lr*b.grad
        w.grad.zero_()
        b.grad.zero_()
        if (epoch+1)%20 == 0:
            print(f"Epoch{epoch+1}: w:{w.item():.4f},b:{b.item():.4f}, loss:{loss.item():.4f}")

# threexplusone()
# twotimes()
# er()
print("Helloooo")