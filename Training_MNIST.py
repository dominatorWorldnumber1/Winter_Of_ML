import torch 
import numpy as np
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader,TensorDataset
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def accuracyFunc(trueVal,PredictedVal):
    return (trueVal==PredictedVal).float().mean().item()
def read_idx_train(path):
    with open(path,"rb") as f:
        raw = np.frombuffer(f.read(),dtype = np.uint8,offset=16)
    return raw.reshape(-1,28,28)
def read_idx_label(path):
    with open(path,"rb") as f:
        return np.frombuffer(f.read(),dtype=np.uint8,offset=8)
X_train = read_idx_train(r"E:\Fashion3\train-images-idx3-ubyte").astype(np.float32)/255.0
y_train = read_idx_label(r"E:\Fashion4\train-labels-idx1-ubyte").astype(np.int64)

X_test = read_idx_train(r"E:\fashion1\t10k-images-idx3-ubyte").astype(np.float32)/255.0
y_test = read_idx_label(r"E:\Fashion2\t10k-labels-idx1-ubyte").astype(np.int64)

X_train = torch.from_numpy(X_train).view(-1,1,28,28).to(device)
y_train = torch.from_numpy(y_train).to(device)
X_test = torch.from_numpy(X_test).view(-1,1,28,28).to(device)
y_test = torch.from_numpy(y_test).to(device)

train_dataset = TensorDataset(X_train,y_train)
test_dataset = TensorDataset(X_test,y_test)

train_loader = DataLoader(train_dataset,batch_size=32,shuffle=True)
test_loader = DataLoader(test_dataset,batch_size=32,shuffle=False)
torch.manual_seed(42)
class FashionMNIST(nn.Module):
    def __init__(self,input_shape:int,hidden_units:int,output_shape:int):
        super().__init__()
        """self.layer_stack = nn.Sequential(
            #nn.Linear(in_features=input_shape,out_features=hidden_units),
            nn.SiLU(),
            nn.Linear(in_features=hidden_units,out_features=hidden_units),
            nn.Dropout(0.2),
            nn.SiLU(),
            nn.Linear(in_features=hidden_units,out_features=hidden_units),
            nn.Dropout(0.2),
            nn.SiLU(),
            nn.Linear(in_features=hidden_units,out_features=output_shape)
        ) Tried linear layer stack but stuck around 89%
        """
        self.layer_stack = nn.Sequential(
            nn.Conv2d(in_channels=input_shape,out_channels=hidden_units,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=hidden_units,out_channels=hidden_units,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Flatten(1),
            nn.ReLU(),
            nn.Linear(in_features = hidden_units*7*7,out_features = output_shape)
            )
    def forward(self,x):
        return self.layer_stack(x)
model = FashionMNIST(input_shape=1,hidden_units=128,output_shape=10)
loss = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(params=model.parameters(),lr = 0.001,weight_decay  = 1e-4)
epochs = 25
model.to(device)
train_loss,test_acc,test_loss = 0,0,0
for epoch in range(epochs):
    train_loss = 0
    for batch,(X,y) in enumerate(train_loader):
        model.train()
        y_pred = model(X)
        ls = loss(y_pred,y)
        optimizer.zero_grad()
        ls.backward()
        optimizer.step()
        train_loss+=ls.item()
    train_loss/=len(train_loader)
    test_loss ,test_acc =0,0
    model.eval()
    with torch.inference_mode():
        for X,y in test_loader:
            test_pred = model(X)
            test_loss+= loss(test_pred,y).item()
            test_acc+= accuracyFunc(trueVal=y,PredictedVal=test_pred.argmax(dim=1))
        test_loss/=len(test_loader)
        test_acc/=len(test_loader)
    print(f"\nTrain Loss :{train_loss:.2f} | Test loss : {test_loss:.2f} | Accuracy : {test_acc*100}%")




