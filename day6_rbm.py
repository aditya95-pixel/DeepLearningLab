# ! pip install torch torchvision matplotlib

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda x: x.view(-1))])

train_loader = torch.utils.data.DataLoader(
    torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform),
    batch_size=64, shuffle=True
)

class RBM(nn.Module):
    def __init__(self, n_visible=784, n_hidden=128):
        super(RBM, self).__init__()
        self.n_visible = n_visible
        self.n_hidden = n_hidden

        self.W = nn.Parameter(torch.randn(n_hidden, n_visible) * 0.01)
        self.h_bias = nn.Parameter(torch.zeros(n_hidden))  # Hidden bias
        self.v_bias = nn.Parameter(torch.zeros(n_visible))  # Visible bias

    def sample_from_p(self, p):
        return torch.bernoulli(p)

    def v_to_h(self, v):
        p_h = torch.sigmoid(F.linear(v, self.W, self.h_bias))
        return p_h, self.sample_from_p(p_h)

    def h_to_v(self, h):
        p_v = torch.sigmoid(F.linear(h, self.W.t(), self.v_bias))
        return p_v, self.sample_from_p(p_v)

    def forward(self, v):
        p_h, h = self.v_to_h(v)
        p_v, v_recon = self.h_to_v(h)
        return v_recon

    def contrastive_divergence(self, v, lr=0.01, k=5):
        v_k = v
        for _ in range(k):
            p_h, h = self.v_to_h(v_k)
            p_v, v_k = self.h_to_v(h)

        p_h0, h0 = self.v_to_h(v)
        p_hk, _ = self.v_to_h(v_k)

        self.W.data += lr * ((torch.matmul(h0.t(), v) - torch.matmul(p_hk.t(), v_k)) / v.size(0))
        self.v_bias.data += lr * torch.mean(v - v_k, dim=0)
        self.h_bias.data += lr * torch.mean(p_h0 - p_hk, dim=0)

        loss = torch.mean((v - v_k) ** 2)
        return loss

import torch.nn.functional as F

rbm = RBM(n_visible=784, n_hidden=128).to(device)
epochs = 50
lr = 0.01

losses = []

for epoch in range(epochs):
    epoch_loss = 0
    for batch, _ in train_loader:
        batch = batch.to(device)
        loss = rbm.contrastive_divergence(batch, lr)
        epoch_loss += loss.item()
    avg_loss = epoch_loss / len(train_loader)
    losses.append(avg_loss)
    print(f"Epoch {epoch+1}/{epochs}, Reconstruction Loss: {avg_loss:.4f}")

def visualize_reconstruction(rbm, data_loader, n_images=6):
    batch, _ = next(iter(data_loader))
    batch = batch[:n_images].to(device)
    with torch.no_grad():
        recon = rbm(batch)

    batch = batch.cpu().view(-1, 28, 28)
    recon = recon.cpu().view(-1, 28, 28)

    fig, axes = plt.subplots(2, n_images, figsize=(n_images * 2, 4))
    for i in range(n_images):
        axes[0, i].imshow(batch[i], cmap='gray')
        axes[0, i].axis('off')
        axes[1, i].imshow(recon[i], cmap='gray')
        axes[1, i].axis('off')

    axes[0, 0].set_ylabel("Original")
    axes[1, 0].set_ylabel("Reconstructed")
    plt.tight_layout()
    plt.show()

visualize_reconstruction(rbm, train_loader)

def generate_samples(rbm, num_samples=6, gibbs_steps=100):
    samples = torch.bernoulli(torch.rand(num_samples, rbm.n_visible)).to(device)

    for _ in range(gibbs_steps):
        _, h = rbm.v_to_h(samples)
        _, samples = rbm.h_to_v(h)

    samples = samples.view(-1, 28, 28).cpu().detach()
    fig, axes = plt.subplots(1, num_samples, figsize=(num_samples * 2, 2))
    for i in range(num_samples):
        axes[i].imshow(samples[i], cmap='gray')
        axes[i].axis('off')
    plt.suptitle("Generated Samples via Gibbs Sampling")
    plt.tight_layout()
    plt.show()

generate_samples(rbm)