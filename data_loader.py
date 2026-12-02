import torch
from torchvision import datasets, transforms
import numpy as np

def load_mnist(n_train=20000, n_test=2000):
    transform = transforms.ToTensor()
    train_set = datasets.MNIST(root='./data', train=True,  download=True, transform=transform)
    test_set  = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    # Flatten 28x28 → 784-dim vectors, keep n samples for speed
    X_train = train_set.data[:n_train].numpy().reshape(n_train, -1).astype(np.float32) / 255.0
    y_train = train_set.targets[:n_train].numpy()
    X_test  = test_set.data[:n_test].numpy().reshape(n_test, -1).astype(np.float32) / 255.0
    y_test  = test_set.targets[:n_test].numpy()

    return X_train, y_train, X_test, y_test