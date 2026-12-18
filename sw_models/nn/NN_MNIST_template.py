import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

""" template """
"""
choose hyperparameter and network architecture
"""


# setup neural network
class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear()
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear()

    def forward(self, x):

        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x


def main():
    """ hyperparameter setup """

    batch_size = 100
    learning_rate = 0.001
    epochs = 10

    """ load dataset """

    # load MNIST dataset
    train_data = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transforms.ToTensor()
    )

    test_data = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True
    )

    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False
    )

    """ setup neural network and define loss + optimizer """

    # model
    model = NeuralNetwork()

    # loss
    criterion = nn.CrossEntropyLoss()

    # optimizer
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate
    )

    """ training """

    model.train()

    for epoch in range(epochs):

        total_loss = 0

        for images, labels in train_loader:

            # forward propagation / forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # backpropagation
            optimizer.zero_grad()
            loss.backward()

            # update weights
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, "
              f"Loss: {total_loss/len(train_loader):.4f}")

    """ validation """

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            outputs = model(images)
            predicted = outputs.argmax(dim=1)

            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    print(f"Test Accuracy: {100 * correct / total:.2f} %")


if __name__ == "__main__":
    main()
