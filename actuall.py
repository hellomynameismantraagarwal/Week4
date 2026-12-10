import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import GTSRB
from torchvision import transforms
import matplotlib.pyplot as plt


# 1. PREPARE THE DATA

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

dataset = GTSRB(
    root="data",
    split="train",
    download=True,
    transform=transform,
)

val_size = int(0.2 * len(dataset))
train_size = len(dataset) - val_size

train_part, val_part = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42),
)

train_loader = DataLoader(train_part, batch_size=64, shuffle=True)
val_loader = DataLoader(val_part, batch_size=64, shuffle=False)


# 2. DEFINE THE CNN

class TrafficSignCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 43),
        )

    def forward(self, x):
        return self.network(x)


# 3. CREATE THE MODEL AND TRAINING TOOLS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TrafficSignCNN().to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 10
train_losses = []
val_losses = []

print(f"Using: {device}")
print(f"Training images: {len(train_part)}")
print(f"Validation images: {len(val_part)}")


# 4. TRAIN AND VALIDATE AFTER EACH EPOCH

for epoch in range(epochs):

    # Training
    model.train()
    train_loss_sum = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        scores = model(images)
        loss = loss_fn(scores, labels)

        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item() * labels.size(0)

    train_loss = train_loss_sum / len(train_part)
    train_losses.append(train_loss)

    # Validation
    model.eval()
    val_loss_sum = 0.0
    correct = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            scores = model(images)
            loss = loss_fn(scores, labels)

            val_loss_sum += loss.item() * labels.size(0)

            predicted = scores.argmax(dim=1)
            correct += (predicted == labels).sum().item()

    val_loss = val_loss_sum / len(val_part)
    val_accuracy = correct / len(val_part)
    val_losses.append(val_loss)

    print(
        f"Epoch {epoch + 1}: "
        f"train loss={train_loss:.4f}, "
        f"val loss={val_loss:.4f}, "
        f"val accuracy={val_accuracy:.2%}"
    )


# 5. CHECK THE SEPARATE GTSRB TEST SET

test_dataset = GTSRB(
    root="data",
    split="test",
    download=True,
    transform=transform,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
)

model.eval()
test_correct = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        scores = model(images)
        predicted = scores.argmax(dim=1)

        test_correct += (predicted == labels).sum().item()

test_accuracy = test_correct / len(test_dataset)
print(f"Test accuracy: {test_accuracy:.2%}")


# 6. SAVE THE LEARNED WEIGHTS

torch.save(model.state_dict(), "traffic_sign_cnn.pt")
print("Saved model weights to traffic_sign_cnn.pt")


# 7. SAVE AND DISPLAY THE LOSS GRAPH

epoch_numbers = range(1, len(train_losses) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epoch_numbers, train_losses, marker="o", label="Training loss")
plt.plot(epoch_numbers, val_losses, marker="o", label="Validation loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GTSRB Training and Validation Loss")
plt.legend()
plt.grid(True)

plt.savefig("loss_curves.png", dpi=150, bbox_inches="tight")
plt.show()


# 8. SHOW ONE RANDOM TRAINING IMAGE AND ITS PREDICTION

random_index = random.randrange(len(train_part))
image, actual_label = train_part[random_index]

model.eval()
with torch.no_grad():
    image_batch = image.unsqueeze(0).to(device)
    scores = model(image_batch)
    predicted_label = scores.argmax(dim=1).item()

plt.figure(figsize=(4, 4))
plt.imshow(image.permute(1, 2, 0))
plt.title(
    f"Actual class: {actual_label} | "
    f"Predicted class: {predicted_label}"
)
plt.axis("off")
plt.show()
