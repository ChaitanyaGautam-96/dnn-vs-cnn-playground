"""
01 — Deep Neural Network (DNN) on Tabular Data (Iris Dataset)
Goal: Learn how a standard fully-connected network learns from flat numbers.
"""

import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

os.makedirs("results", exist_ok=True)

# 1. Load & prepare tabular data (4 numeric features -> 3 flower classes)

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
)

scaler =  StandardScaler()
X_train = torch.tensor(scaler.fit_transform(X_train), dtype=torch.float32)
X_test = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# 2. Define your DNN model

class TabularDNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )

    def forward(self, x):
        return self.net(x)

model = TabularDNN()
print(f"DNN Total Parameters: {sum(p.numel() for p in model.parameters())}")

# 3. Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 4. Training Loop
losses = []
epochs = 80

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

# 5. Evaluate on Test Set
model.eval()
with torch.no_grad():
    preds = model(X_test).argmax(dim=1)
    acc = (preds == y_test).float().mean().item() * 100
    print(f"DNN Test Accuracy: {acc:.2f}%")

# 6. Save Loss Curve for your LinkedIn post
plt.figure(figsize=(6, 4))
plt.plot(losses, color="#38bdf8", linewidth=2)
plt.title("DNN Training Loss (Iris Tabular)")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("results/dnn_loss.png", dpi=150)
print("Saved results/dnn_loss.png")
