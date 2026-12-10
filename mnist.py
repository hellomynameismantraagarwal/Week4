
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision import transforms
import matplotlib.pyplot as plt


# 1. Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# 2. Prepare images
image_transform = transforms.ToTensor()


# 3. Load MNIST training and testing datasets
train_dataset = MNIST(
    root="data",
    train=True,
    download=True,
    transform=image_transform
)

test_data = MNIST(
    root="data",
    train=False,
    download=True,
    transform=image_transform
)


# 4. Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=64,
    shuffle=False
)


# 5. Define the neural network
class DigitModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(28 * 28, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.net(x)


# 6. Initialize model
model = DigitModel().to(device)


# 7. Define loss function and optimizer
loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# 8. Train the model
epochs = 5

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for images, labels in train_loader:

        # Flatten images from [64, 1, 28, 28] to [64, 784]
        images = images.view(images.size(0), -1).to(device)

        labels = labels.to(device)

        # Reset gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = loss_fn(outputs, labels)

        # Backward pass
        loss.backward()

        # Update weights
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch+1}/{epochs}, "
        f"Average Loss: {avg_loss:.4f}"
    )


# 9. Evaluate the model
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.view(images.size(0), -1).to(device)

        labels = labels.to(device)

        outputs = model(images)

        # Get predicted digit
        prediction = outputs.argmax(dim=1)

        correct += (prediction == labels).sum().item()

        total += labels.size(0)


accuracy = 100 * correct / total

print(f"\nTotal Test Accuracy: {accuracy:.2f}%")


# 10. Save the trained model
torch.save(model.state_dict(), "mnist_model.pth")

print("Model saved successfully!")


# 11. Test one individual image
index = 0

image, true_label = test_data[index]

# Display image
plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Actual Label: {true_label}")
plt.axis("off")
plt.show()


# 12. Predict the digit
image_flat = image.view(1, -1).to(device)

model.eval()

with torch.no_grad():

    output = model(image_flat)

    predicted_label = output.argmax(dim=1)

print("User picked image index:", index)
print("Actual label:", true_label)
print("Model prediction:", predicted_label.item())















def transfom():
    image_transform = transforms.Compose([
        transforms.Resize((32,32)), transforms.ToTensor()
        ])
    train_dataset = MNIST(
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
