# %%
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# %%
data_dir = "data/data"
if not os.path.exists(data_dir):
    data_dir = "homeworks_and_practice/08-deepl/homework/data/data"

base_transform = transforms.Compose([
    transforms.Resize((200, 200)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=base_transform)
evaluation_dataset = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=base_transform)

loader_generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(
    train_dataset,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=loader_generator,
)
evaluation_loader = DataLoader(
    evaluation_dataset,
    batch_size=20,
    shuffle=False,
    num_workers=0,
)

# %%
class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = nn.functional.relu(self.hidden(x))
        return self.output(x)

model = HairModel().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)

total_params = sum(p.numel() for p in model.parameters())
print(f"Q2 - Total parameters: {total_params}")

# %%
def train_epochs(model, train_loader, eval_loader, criterion, optimizer, num_epochs=10):
    history = {"acc": [], "loss": [], "val_acc": [], "val_loss": []}

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in eval_loader:
                images = images.to(device)
                labels = labels.float().unsqueeze(1).to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                preds = (torch.sigmoid(outputs) >= 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total

        history["loss"].append(epoch_loss)
        history["acc"].append(epoch_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)

        print(
            f"Epoch {epoch + 1:2d}/{num_epochs} | "
            f"loss: {epoch_loss:.4f} - acc: {epoch_acc:.4f} | "
            f"val_loss: {epoch_val_loss:.4f} - val_acc: {epoch_val_acc:.4f}"
        )

    return history

# %%
print("\n--- Stage 1: Training without augmentation (10 epochs) ---")
hist_stage1 = train_epochs(model, train_loader, evaluation_loader, criterion, optimizer, num_epochs=10)

print(f"\nQ3 - Median of training accuracy: {np.median(hist_stage1['acc']):.4f}")
print(f"Q4 - Std of training loss: {np.std(hist_stage1['loss']):.4f}")

# %%
print("\n--- Stage 2: Training with data augmentation (10 more epochs) ---")
aug_transform = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.RandomRotation(
        50,
        interpolation=transforms.InterpolationMode.NEAREST,
    ),
    transforms.RandomResizedCrop(
        200,
        scale=(0.9, 1.0),
        ratio=(0.9, 1.1),
        interpolation=transforms.InterpolationMode.BILINEAR,
    ),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

train_dataset_aug = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=aug_transform)
train_loader_aug = DataLoader(
    train_dataset_aug,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=loader_generator,
)

hist_stage2 = train_epochs(model, train_loader_aug, evaluation_loader, criterion, optimizer, num_epochs=10)

print(f"\nQ5 - Mean of test loss (Stage 2): {np.mean(hist_stage2['val_loss']):.4f}")
print(f"Q6 - Mean of test accuracy for last 5 epochs (6-10): {np.mean(hist_stage2['val_acc'][5:]):.4f}")