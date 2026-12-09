import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 1. Prepare images when the dataset retrieves them
image_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

# 2. Load the GTSRB training dataset
train_dataset = datasets.GTSRB(
    root="data",
    split="train",
    download=True,
    transform=image_transform,
)

# 3. Group examples into batches
train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
)

# Get one batch: 16 images and their 16 correct labels
batch_images, batch_labels = next(iter(train_loader))


# 4. Define the CNN
class TrafficSignCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(8 * 16 * 16, 43)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x


# 5. Pass the batch through the model
model = TrafficSignCNN()
scores = model(batch_images)

# 6. Compare the scores with the correct labels
loss_fn = nn.CrossEntropyLoss()
loss = loss_fn(scores, batch_labels)

# Choose the highest-scoring class for each image
predicted_classes = scores.argmax(dim=1)

print("Images:", batch_images.shape)
print("Labels:", batch_labels.shape)
print("Scores:", scores.shape)
print("Predicted classes:", predicted_classes.shape)
print("Loss:", loss.item())

optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)

for epoch in range(3):
    total_loss = 0.0
    image_count = 0

    for images, labels in train_loader:
        optimizer.zero_grad()

        scores = model(images)
        loss = loss_fn(scores, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        image_count += len(labels)

    print(f"Epoch {epoch+1}, training loss: {total_loss/image_count:.4f}")

    

