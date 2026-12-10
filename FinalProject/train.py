from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "trained_model.pth"

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Use CUDA if available for faster training, otherwise CPU is ok
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")


# Training transform includes slight rotation/translation to handle messy handwriting
train_transform = transforms.Compose([
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),                                  # RGB of 0-255 becomes float 0.0 to 1.0
    transforms.Normalize((0.5,), (0.5,), inplace=False),    # From (0.0 to 1.0) to (-1.0 to 1.0)
])

# The same as the training transform but without the random changes
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,), inplace=False),
])

# Download and split MNIST dataset (50k Train / 10k Validation / 10k Test)
raw_train_data = datasets.MNIST(
    root=str(BASE_DIR / "MNIST_data"), train=True, download=True
)
train_sub, val_sub = random_split(raw_train_data, [50000, 10000])

# Wrapper to apply different transforms to train and validation splits
# The methods defined allow us to use this class in DataLoader()
class TransformSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.subset)


train_dataset = TransformSubset(train_sub, transform=train_transform)
val_dataset = TransformSubset(val_sub, transform=test_transform)

# Hyperparameters
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 15

# These DataLoaders feed the training and validation loops.
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# The actual model class
class DigitMLP(nn.Module):
    def __init__(self):
        super(DigitMLP, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 512)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.2)

        self.fc2 = nn.Linear(512, 256)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(0.2)

        self.fc3 = nn.Linear(256, 128)
        self.relu3 = nn.ReLU()

        self.fc4 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.flatten(x)
        h1 = self.drop1(self.relu1(self.fc1(x)))
        h2 = self.drop2(self.relu2(self.fc2(h1)))
        h3 = self.relu3(self.fc3(h2))
        return self.fc4(h3)

    def get_hidden_activations(self, x):
        """Extract hidden layer activations."""
        x = self.flatten(x)
        h1 = self.relu1(self.fc1(x))
        h2 = self.relu2(self.fc2(h1))
        return h1, h2


model = DigitMLP().to(device)

# Print exact architecture stats required for the report
total_weights = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("\n--- Model Summary for Report ---")
print("Layers: Input (784) -> Hidden 1 (512) -> Hidden 2 (256) -> Hidden 3 (128) -> Output (10)")
print(f"Total Trainable Weights/Parameters: {total_weights:,}\n")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


# Training and Validation per Epoch
train_losses, val_losses = [], []

for epoch in range(EPOCHS):
    model.train()
    running_train_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_train_loss += loss.item() * images.size(0)

    epoch_train_loss = running_train_loss / len(train_loader.dataset)
    train_losses.append(epoch_train_loss)

    model.eval()
    running_val_loss = 0.0
    correct_val = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_val_loss += loss.item() * images.size(0)
            correct_val += (outputs.argmax(dim=1) == labels).sum().item()

    epoch_val_loss = running_val_loss / len(val_loader.dataset)
    val_acc = (correct_val / len(val_loader.dataset)) * 100
    val_losses.append(epoch_val_loss)

    print(
        f"Epoch [{epoch + 1:02d}/{EPOCHS:02d}] | Train Loss: {epoch_train_loss:.4f} | "
        f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {val_acc:.2f}%"
    )

# Training history plot is part of the training run.
plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), train_losses, label="Training Loss", marker="o")
plt.plot(range(1, EPOCHS + 1), val_losses, label="Validation Loss", marker="s")
plt.title("Training vs. Validation Loss Over Iterations w/ Batch Size " + str(BATCH_SIZE) + ", Learning Rate " + str(LEARNING_RATE))
plt.xlabel("Epochs")
plt.ylabel("Cross-Entropy Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(BASE_DIR / f"loss_curve_{BATCH_SIZE}_{LEARNING_RATE}_{EPOCHS}.png")
plt.show()

# Save trained model weights; run evaluate.py after this script completes.
torch.save(model.state_dict(), MODEL_PATH)
print(f"Saved trained model weights to: {MODEL_PATH}")
