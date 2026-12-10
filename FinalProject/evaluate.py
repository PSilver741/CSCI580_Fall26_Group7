import glob
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "trained_model.pth"
BATCH_SIZE = 64

# This file should only be used to evaluate images with a pre existing model
if not MODEL_PATH.is_file():
    raise SystemExit(f"Trained model not found at {MODEL_PATH}. Run `python train.py` first to train and save it.")

import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms


torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running evaluation on device: {device}")

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,), inplace=False),
])


class TransformSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        image, label = self.subset[index]
        if self.transform:
            image = self.transform(image)
        return image, label

    def __len__(self):
        return len(self.subset)


class DigitMLP(nn.Module):
    def __init__(self):
        super(DigitMLP, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 512)  # 28 * 28 = 784 pixels 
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

# Reads PNG files formatted as <label>-<groupID>-<memberID>.png
# and breaks them into images, labels (which digit 0-9), and group IDs
def ProjectDataLoader(folder_path):
    images = []
    labels = []

    for file_path in sorted(glob.glob(os.path.join(str(folder_path), "*.png"))):
        filename = os.path.basename(file_path)
        parts = os.path.splitext(filename)[0].split("-")

        if len(parts) != 3:
            continue

        try:
            label = int(parts[0])
        except ValueError:
            print(f"Skipping invalid filename: {filename}") # Should never happen
            continue

        # make sure images are 28x28 and grayscale
        image = Image.open(file_path).convert("L").resize((28, 28))
        image_array = np.array(image, dtype=np.uint8)

        # if the number is dark on a light background, invert the image to match MNIST format
        if np.mean(image_array[0, :]) > 127:
            image_array = np.array(ImageOps.invert(image), dtype=np.uint8)

        images.append(image_array)
        labels.append(label)

    return images, np.array(labels)

# Compare predicted digit to label to see how accurate the model is
def evaluate_dataset(model, dataloader, title_prefix):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            predictions = model(images).argmax(dim=1).cpu().numpy()
            all_preds.extend(predictions)
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = np.mean(all_preds == all_labels) * 100
    print(f"\n==================== {title_prefix} ====================")
    print(f"Accuracy: {accuracy:.2f}% | Error Rate: {100.0 - accuracy:.2f}%")
    print(classification_report(all_labels, all_preds, digits=4, zero_division=0))

    matrix = confusion_matrix(all_labels, all_preds, labels=range(10))
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=range(10),
        yticklabels=range(10),
    )
    plt.title(f"Confusion Matrix: {title_prefix}")
    plt.xlabel("Predicted Digit")
    plt.ylabel("True Digit")
    plt.tight_layout()
    output_name = title_prefix.lower().replace(" ", "_")
    plt.savefig(BASE_DIR / f"{output_name}_heat.png")
    plt.show()

    return all_preds, all_labels


model = DigitMLP().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
print(f"Loaded trained model from: {MODEL_PATH}")

mnist_test_dataset = datasets.MNIST(
    root=str(BASE_DIR / "MNIST_data"),
    train=False,
    download=True,
    transform=test_transform,
)

mnist_test_loader = DataLoader(mnist_test_dataset, batch_size=BATCH_SIZE, shuffle=True)

evaluate_dataset(model, mnist_test_loader, "MNIST")

# Evaluate and plot the group-collected handwritten images.
images, labels = ProjectDataLoader(BASE_DIR / "digits")
if images:
    image_tensors = torch.stack([test_transform(Image.fromarray(image)) for image in images])
    label_tensor = torch.tensor(labels, dtype=torch.long)

    project_loader = DataLoader(TensorDataset(image_tensors, label_tensor), batch_size=BATCH_SIZE, shuffle=False)
    
    predictions, labels = evaluate_dataset(model, project_loader, "Groups")

    images_per_page = 25
    page_count = (len(images) + images_per_page - 1) // images_per_page
    figure, axes = plt.subplots(5, 5, figsize=(12, 9))
    axes = np.array(axes).reshape(-1)
    figure.subplots_adjust(left=0.04, right=0.96, bottom=0.12, top=0.84, hspace=0.48, wspace=0.2)

    previous_button_ax = figure.add_axes([0.38, 0.035, 0.1, 0.05])
    next_button_ax = figure.add_axes([0.52, 0.035, 0.1, 0.05])
    previous_button = Button(previous_button_ax, "Previous")
    next_button = Button(next_button_ax, "Next")
    page_state = {"index": 0}

    def show_page(page):
        page = max(0, min(page, page_count - 1))
        page_state["index"] = page
        start = page * images_per_page

        for offset, axis in enumerate(axes):
            axis.clear()
            image_index = start + offset
            if image_index < len(images):
                axis.imshow(images[image_index], cmap="gray")
                axis.set_title(
                    f"True: {labels[image_index]} | Pred: {predictions[image_index]}",
                    color="green" if labels[image_index] == predictions[image_index] else "red",
                    fontsize=9,
                    pad=8,
                )
            axis.axis("off")

        figure.suptitle(
            f"Evaluated Group-Collected Handwritten Digits (Page {page + 1} of {page_count})",
            y=0.97,
        )
        previous_button.set_active(page > 0)
        next_button.set_active(page < page_count - 1)
        figure.savefig(BASE_DIR / "evaluated_group_digits.png")
        figure.canvas.draw_idle()

    previous_button.on_clicked(lambda _event: show_page(page_state["index"] - 1))
    next_button.on_clicked(lambda _event: show_page(page_state["index"] + 1))
    show_page(0)
    plt.show()
else:
    print(f"No valid PNG images found in {BASE_DIR / 'digits'}; skipping image evaluation.")    # should never happen
