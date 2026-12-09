import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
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














def transfom():
    image_transform = transforms.Compose([
        transforms.Resize((32,32)), transforms.ToTensor()
        ])
    train_dataset = datasets.GTSRB(
        root = "data",
        split = "train",
        download=True,
        transform=image_transform,
    )
    image, label = train_dataset[0]

    print(f"One image: {image.shape}")
    print(f"Its label: {label}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
    )
    batch_images, batch_labels = next(iter(train_loader))

    print(f"Image batch: {batch_images.shape}")
    print(f"Label batch: {batch_labels.shape}")


def datasetsandloaders():
    x = torch.tensor([[1.], [2.], [3.], [4.], [5.], [6.]])
    y = torch.tensor([[2.], [4.], [6.], [8.], [10.], [12.]])

    dataset = TensorDataset(x, y) #Pairs values at the same position
    print(dataset[2])
    print(dataset[0])

    loader = DataLoader(dataset, batch_size = 2, shuffle = False)
    for batch_x, batch_y in loader: 
        print("Input", batch_x)
        print("output", batch_y)

    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    print("Shuffle is True:")
    for batch_x, batch_y in loader:
        print("Input", batch_x)
        print("outpu", batch_y)

print("Hell")