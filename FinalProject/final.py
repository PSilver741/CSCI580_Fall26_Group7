import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Use CUDA if available for faster training, otherwise CPU is ok
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")


# PART 2 - TASK 1 and 2: Read PNG files and set labels
# Reads PNG files formatted as <label>-<groupID>-<memberID>.png
# and breaks them into images, labels (which digit 0-9), and group IDs
def ProjectDataLoader(folder_path="./digits/", return_groups=False):
    images = []
    labels = []
    group_ids = []
    
    file_paths = sorted(glob.glob(os.path.join(folder_path, "*.png")))
    
    for file_path in file_paths:
        filename = os.path.basename(file_path)              # 0-1-3.png
        name_without_ext = os.path.splitext(filename)[0]    # 0-1-3
        parts = name_without_ext.split("-")                 # 0, 1, 3
        
        if len(parts) == 3:
            try:
                label = int(parts[0])       # Which digit, 0 in example 0-1-3.png
                group_id = int(parts[1])    # 1
                
                # Convert to 8-bit grayscale and force 28x28 resolution
                # Should already be 28x28 but this enforces it
                img = Image.open(file_path).convert("L").resize((28, 28))
                img_array = np.array(img, dtype=np.uint8)
                
                # Auto-fix if a student submitted black text on white background
                # (MNIST has a black background, so average border pixel is dark)
                if np.mean(img_array[0, :]) > 127:
                    img = ImageOps.invert(img)
                    img_array = np.array(img, dtype=np.uint8)
                
                images.append(img_array)
                labels.append(label)
                group_ids.append(group_id)
            except ValueError:
                print(f"Skipping invalid filename: {filename}") # This should never happen
                
    if return_groups:
        return np.array(images), np.array(labels), np.array(group_ids)
    return np.array(images), np.array(labels)


# PART 2 - TASK 3: Data Enhancement & Normalization 

# Training transform includes slight rotation/translation to handle messy handwriting
train_transform = transforms.Compose([
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),                                  # RGB of 0-255 becomes float 0.0 to 1.0
    transforms.Normalize((0.5,), (0.5,), inplace=False)     # From (0.0 to 1.0) to (-1.0 to 1.0)
])

# Standard transform for validation and testing (Slide 12)
# The same as the training transform but without the random changes
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,), inplace=False)
])

# Download and split MNIST dataset (50k Train / 10k Validation / 10k Test)
raw_train_data = datasets.MNIST(root="./MNIST_data/", train=True, download=True)
mnist_test_dataset = datasets.MNIST(root="./MNIST_data/", train=False, download=True, transform=test_transform)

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

train_sub, val_sub = random_split(raw_train_data, [50000, 10000])
train_dataset = TransformSubset(train_sub, transform=train_transform)   # The training set uses the training transform
val_dataset = TransformSubset(val_sub, transform=test_transform)    # The validation set uses the test transform
                                                                    # The  test set already has the test transform applied
# Hyperparameters
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 15

# The DataLoader objects we make here are what will actually feed the data to the model
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
mnist_test_loader = DataLoader(mnist_test_dataset, batch_size=BATCH_SIZE, shuffle=False)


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
        out = self.fc4(h3)
        return out

    def get_hidden_activations(self, x):
        """Helper for Slide 18 Extra: Extract hidden layer activations."""
        x = self.flatten(x)
        h1 = self.relu1(self.fc1(x))
        h2 = self.relu2(self.fc2(h1))
        return h1, h2

model = DigitMLP().to(device)

# Print exact architecture stats required for Slide 18
# A visual representation of this is preferred but this is fine for now
total_weights = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n--- Model Summary for Report ---")
print(f"Layers: Input (784) -> Hidden 1 (512) -> Hidden 2 (256) -> Hidden 3 (128) -> Output (10)")
print(f"Total Trainable Weights/Parameters: {total_weights:,}\n")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


# TRAINING & VALIDATION LOOP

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
    
    print(f"Epoch [{epoch+1:02d}/{EPOCHS:02d}] | Train Loss: {epoch_train_loss:.4f} | "
          f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {val_acc:.2f}%")

# Save trained model weights for GitHub submission (Slide 19)
torch.save(model.state_dict(), "trained_mlp_model.pth")

# Plot 1: Training vs Validation Loss (Slide 15 & Slide 18)
plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), train_losses, label="Training Loss", marker='o')
plt.plot(range(1, EPOCHS + 1), val_losses, label="Validation Loss", marker='s')
plt.title("Training vs. Validation Loss Over Iterations")
plt.xlabel("Epochs")
plt.ylabel("Cross-Entropy Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("1_loss_curve.png")
plt.show()


# EVALUATION & METRICS 

def evaluate_dataset(model, dataloader, title_prefix):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            preds = model(images).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    acc = np.mean(all_preds == all_labels) * 100
    err = 100.0 - acc
    print(f"\n==================== {title_prefix} ====================")
    print(f"Accuracy: {acc:.2f}% | Error Rate: {err:.2f}%")
    print(classification_report(all_labels, all_preds, digits=4, zero_division=0))
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=range(10), yticklabels=range(10))
    plt.title(f"Confusion Matrix: {title_prefix}")
    plt.xlabel("Predicted Digit")
    plt.ylabel("True Digit")
    plt.tight_layout()
    plt.savefig(f"cm_{title_prefix.lower().replace(' ', '_')}.png")
    plt.show()
    
    return all_preds, all_labels

# Evaluate 1: Standard MNIST Test Dataset
evaluate_dataset(model, mnist_test_loader, "MNIST Test Data")

# Evaluate 2: All Group-Collected Images
raw_images, raw_labels, group_ids = ProjectDataLoader("./digits/", return_groups=True)

if len(raw_images) > 0:
    tensor_images = torch.stack([test_transform(img) for img in raw_images])
    tensor_labels = torch.tensor(raw_labels, dtype=torch.long)
