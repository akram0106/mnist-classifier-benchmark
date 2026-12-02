import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score
import numpy as np

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),                          # §6.3 ReLU activation
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.net(x)

def run_mlp(X_train, y_train, X_test, y_test, epochs=20):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.long)
    X_te = torch.tensor(X_test,  dtype=torch.float32)
    y_te = torch.tensor(y_test,  dtype=torch.long)

    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

    model = MLP(input_dim=X_train.shape[1]).to(device)
    criterion = nn.CrossEntropyLoss()           # §6.2 cross-entropy loss
    optimizer = optim.Adam(model.parameters(), lr=1e-3)  # gradient descent §6.2

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()                     # backpropagation §6.2
            optimizer.step()
            total_loss += loss.item()
        print(f"  Epoch {epoch+1:2d}/{epochs}  Loss: {total_loss/len(loader):.4f}")

    model.eval()
    with torch.no_grad():
        preds = model(X_te.to(device)).argmax(dim=1).cpu().numpy()
    acc = accuracy_score(y_test, preds)
    print(f"MLP Neural Network Accuracy: {acc*100:.2f}%")
    return acc, preds, model