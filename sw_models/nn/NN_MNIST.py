import copy
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Allow importing fp8_152 from sibling folder sw_models/fp8/
_FP8_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fp8"))
if _FP8_DIR not in sys.path:
    sys.path.insert(0, _FP8_DIR)
from fp8_152 import FP8_152

"""
Huynh (2017) 784-126-126-10 MLP on MNIST with ReLU hidden activations
and FP8 [1,5,2] post-training weight quantization
"""


# setup neural network (784 - 126 - 126 - 10 with ReLU)
class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, 126, bias=True)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(126, 126, bias=True)
        self.fc3 = nn.Linear(126, 10, bias=True)

    def forward(self, x):

        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        return x


def quantize_fp8(tensor: torch.Tensor) -> torch.Tensor:
    """Quantizes an FP32 PyTorch tensor into FP8 [1,5,2] values via FP8_152."""
    quantized = [FP8_152.from_float(v).to_float() for v in tensor.view(-1).tolist()]
    return torch.tensor(quantized, dtype=tensor.dtype, device=tensor.device).view_as(tensor)


def evaluate(model: nn.Module, data_loader: DataLoader) -> float:
    """Returns classification accuracy (%) on the given DataLoader."""
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            outputs = model(images)
            predicted = outputs.argmax(dim=1)

            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total


def main():
    """ hyperparameter setup """

    batch_size = 64
    learning_rate = 0.001
    epochs = 12

    """ load dataset """

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

    # load MNIST dataset
    train_data = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transforms.ToTensor()
    )

    test_data = datasets.MNIST(
        root=data_dir,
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
              f"Loss: {total_loss/len(train_loader):.4f}", flush=True)

    """ validation (FP32 baseline) """

    fp32_acc = evaluate(model, test_loader)
    print(f"FP32 Test Accuracy: {fp32_acc:.2f} %", flush=True)

    """ post-training quantization (FP8 [1,5,2]) """

    model_quant = copy.deepcopy(model)

    with torch.no_grad():
        for param in model_quant.parameters():
            param.copy_(quantize_fp8(param))

    """ validation (FP8 quantized weights) """

    fp8_acc = evaluate(model_quant, test_loader)
    print(f"FP8 [1,5,2] Quantized Test Accuracy: {fp8_acc:.2f} %", flush=True)


if __name__ == "__main__":
    main()
