"""
Variational AutoEncoder (VAE) for image generation
Optimized for Apple Silicon with MPS support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Tuple


@dataclass
class VAEConfig:
    """Configuration for VAE model"""
    image_size: int = 256
    image_channels: int = 3
    latent_dim: int = 256
    hidden_dims: Tuple[int, ...] = (32, 64, 128, 256, 512)
    beta: float = 1.0  # Weight for KL divergence


class Encoder(nn.Module):
    """
    Encoder network that maps images to latent distribution parameters
    """
    def __init__(self, config: VAEConfig):
        super().__init__()

        self.config = config
        modules = []

        in_channels = config.image_channels

        # Build convolutional encoder
        for h_dim in config.hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, h_dim, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(h_dim),
                    nn.LeakyReLU(0.2, inplace=True)
                )
            )
            in_channels = h_dim

        self.encoder = nn.Sequential(*modules)

        # Calculate the size after convolutions
        # Each conv with stride=2 divides by 2
        self.final_size = config.image_size // (2 ** len(config.hidden_dims))
        self.flatten_dim = config.hidden_dims[-1] * self.final_size * self.final_size

        # Latent distribution parameters
        self.fc_mu = nn.Linear(self.flatten_dim, config.latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, config.latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input to latent distribution parameters

        Args:
            x: Input images [batch, channels, height, width]

        Returns:
            mu: Mean of latent distribution [batch, latent_dim]
            logvar: Log variance of latent distribution [batch, latent_dim]
        """
        h = self.encoder(x)
        h = torch.flatten(h, start_dim=1)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar


class Decoder(nn.Module):
    """
    Decoder network that maps latent codes to images
    """
    def __init__(self, config: VAEConfig, encoder_final_size: int):
        super().__init__()

        self.config = config
        self.final_size = encoder_final_size

        # Project latent to spatial features
        self.fc = nn.Linear(
            config.latent_dim,
            config.hidden_dims[-1] * self.final_size * self.final_size
        )

        # Build transposed convolutional decoder
        modules = []
        hidden_dims = list(reversed(config.hidden_dims))

        for i in range(len(hidden_dims) - 1):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(
                        hidden_dims[i],
                        hidden_dims[i + 1],
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        output_padding=1
                    ),
                    nn.BatchNorm2d(hidden_dims[i + 1]),
                    nn.LeakyReLU(0.2, inplace=True)
                )
            )

        self.decoder = nn.Sequential(*modules)

        # Final layer to get RGB image
        self.final_layer = nn.Sequential(
            nn.ConvTranspose2d(
                hidden_dims[-1],
                config.image_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),
            nn.Tanh()  # Output in [-1, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent code to image

        Args:
            z: Latent codes [batch, latent_dim]

        Returns:
            Reconstructed images [batch, channels, height, width]
        """
        h = self.fc(z)
        h = h.view(-1, self.config.hidden_dims[-1], self.final_size, self.final_size)
        h = self.decoder(h)
        output = self.final_layer(h)

        return output


class VAE(nn.Module):
    """
    Complete Variational AutoEncoder model
    """
    def __init__(self, config: VAEConfig):
        super().__init__()

        self.config = config
        self.encoder = Encoder(config)
        self.decoder = Decoder(config, self.encoder.final_size)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + std * epsilon

        Args:
            mu: Mean [batch, latent_dim]
            logvar: Log variance [batch, latent_dim]

        Returns:
            Sampled latent codes [batch, latent_dim]
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through VAE

        Args:
            x: Input images [batch, channels, height, width]

        Returns:
            reconstruction: Reconstructed images
            mu: Latent distribution mean
            logvar: Latent distribution log variance
        """
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decoder(z)

        return reconstruction, mu, logvar

    def sample(self, num_samples: int, device: str = "mps") -> torch.Tensor:
        """
        Sample random images from the learned distribution

        Args:
            num_samples: Number of images to generate
            device: Device to generate on

        Returns:
            Generated images [num_samples, channels, height, width]
        """
        z = torch.randn(num_samples, self.config.latent_dim).to(device)
        with torch.no_grad():
            samples = self.decoder(z)
        return samples

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode images to latent codes

        Args:
            x: Input images

        Returns:
            Latent codes (mean of distribution)
        """
        mu, _ = self.encoder(x)
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent codes to images

        Args:
            z: Latent codes

        Returns:
            Generated images
        """
        return self.decoder(z)

    def loss_function(
        self,
        reconstruction: torch.Tensor,
        x: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute VAE loss = Reconstruction Loss + KL Divergence

        Args:
            reconstruction: Reconstructed images
            x: Original images
            mu: Latent distribution mean
            logvar: Latent distribution log variance

        Returns:
            loss: Total loss
            loss_dict: Dictionary with loss components
        """
        # Reconstruction loss (MSE)
        recon_loss = F.mse_loss(reconstruction, x, reduction='sum')
        recon_loss = recon_loss / x.size(0)  # Average over batch

        # KL divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_loss / x.size(0)  # Average over batch

        # Total loss with beta weighting
        loss = recon_loss + self.config.beta * kl_loss

        loss_dict = {
            'total_loss': loss.item(),
            'recon_loss': recon_loss.item(),
            'kl_loss': kl_loss.item()
        }

        return loss, loss_dict


def create_vae(
    image_size: int = 256,
    image_channels: int = 3,
    latent_dim: int = 256,
    beta: float = 1.0
) -> VAE:
    """
    Factory function to create a VAE model with custom parameters

    Args:
        image_size: Size of input images (assumes square)
        image_channels: Number of channels (3 for RGB)
        latent_dim: Dimension of latent space
        beta: Weight for KL divergence (beta-VAE)

    Returns:
        VAE model instance
    """
    config = VAEConfig(
        image_size=image_size,
        image_channels=image_channels,
        latent_dim=latent_dim,
        beta=beta
    )
    return VAE(config)
