import torch
import torch.nn as nn

class MyModle(nn.Module):
    def __init__(self):
        super().__init__()
        self.Linear = nn.Linear(1,1)
    def forward(self, x):
        return self.Linear(x)
def train():
    x = torch.tensor([[1.],[3.],[5.],[6.]])
    y = torch.tensor([[2.],[6.],[10.],[12.]])
    model = MyModle()
    epochs = 200
    lossf = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr = 0.01)
    for epoch in range(epochs):
        optimizer.zero_grad()
        yp = model(x)
        loss = lossf(yp, y)
        loss.backward()
        optimizer.step()
        print(f"Epoch:{epoch+1}: w:{model.Linear.weight}, b:{model.Linear.bias}, loss:{loss.item()}")
    with torch.no_grad():
        print(f"Prediction for 7: {model(torch.tensor([[7.]]))}")
print("HHHHHHHHELLOOOO??")