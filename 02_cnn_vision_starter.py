"""
02 — Convolutional Neural Network (CNN) on Images (MNIST Handwritten Digits)
Goal: Learn how a CNN uses sliding 'magnifying-glass' filters to see 2D patterns.
"""

import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

os.makedirs("results", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load MNIST 28x28 grayscale images
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)


# 2. Define your CNN model
# TODO: Build a 2-block CNN:
#   Block 1: nn.Conv2d(1, 16, kernel_size=3, padding=1) -> nn.ReLU() -> nn.MaxPool2d(2)   (28x28 -> 14x14)
#   Block 2: nn.Conv2d(16, 32, kernel_size=3, padding=1) -> nn.ReLU() -> nn.MaxPool2d(2)  (14x14 -> 7x7)
#   Classifier: nn.Flatten() -> nn.Linear(32 * 7 * 7, 128) -> nn.ReLU() -> nn.Linear(128, 10)
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = DigitCNN().to(device)
print(f"CNN Total Parameters: {sum(p.numel() for p in model.parameters())}")

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 3. Training Loop (3 epochs is plenty for >98% accuracy!)
for epoch in range(3):
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch + 1} complete")

# 4. Evaluate on Test Set
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

print(f"CNN Test Accuracy: {100 * correct / total:.2f}%")

# 5. Save a 6-image Prediction Grid for your LinkedIn post
sample_imgs, sample_lbls = next(iter(test_loader))
with torch.no_grad():
    sample_preds = model(sample_imgs[:6].to(device)).argmax(dim=1).cpu()

fig, axes = plt.subplots(1, 6, figsize=(12, 2.5))
for i, ax in enumerate(axes):
    ax.imshow(sample_imgs[i].squeeze(), cmap="gray")
    ax.set_title(f"Pred: {sample_preds[i].item()}\nTrue: {sample_lbls[i].item()}")
    ax.axis("off")
plt.tight_layout()
plt.savefig("results/cnn_predictions.png", dpi=150)
print("Saved results/cnn_predictions.png")

