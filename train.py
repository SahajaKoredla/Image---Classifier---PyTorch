import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

print("Program Started...")

# Transform
transform = transforms.ToTensor()

# Load Dataset
train_data = datasets.CIFAR10(
    root="data", train=True, download=True, transform=transform)
test_data = datasets.CIFAR10(
    root="data", train=False, download=True, transform=transform)

print("Dataset Loaded!")

# DataLoader
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)

# CNN Model


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = nn.Linear(16 * 16 * 16, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv(x)))
        x = x.view(-1, 16 * 16 * 16)
        x = self.fc(x)
        return x


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

accuracy_list = []
loss_list = []

print("Training Started...")

# Train
for epoch in range(2):

    correct = 0
    total = 0
    running_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_accuracy = 100 * correct / total
    epoch_loss = running_loss / len(train_loader)

    accuracy_list.append(epoch_accuracy)
    loss_list.append(epoch_loss)

    print(
        f"Epoch {epoch+1} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_accuracy:.2f}%")

print("Testing...")

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Test Accuracy: {100 * correct / total:.2f}%")

torch.save(model.state_dict(), "models/cnn_model.pth")

print("Model Saved Successfully!")

# Plot Accuracy
plt.figure()
plt.plot(accuracy_list, marker="o")
plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.grid(True)
plt.savefig("plots/accuracy.png")

# Plot Loss
plt.figure()
plt.plot(loss_list, marker="o")
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.savefig("plots/loss.png")

print("Plots Saved Successfully!")
