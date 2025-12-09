"""
Denoising Diffusion Probabilistic Model (DDPM) for image generation
Simplified architecture optimized for Apple Silicon
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Tuple
import math


@dataclass
class DiffusionConfig:
    """Configuration for Diffusion model"""
    image_size: int = 256
    image_channels: int = 3
    timesteps: int = 1000
    beta_start: float = 0.0001
    beta_end: float = 0.02
    model_channels: int = 128
    channel_multipliers: Tuple[int, ...] = (1, 2, 2, 4)
    attention_resolutions: Tuple[int, ...] = (16,)
    num_res_blocks: int = 2


class SinusoidalPositionEmbeddings(nn.Module):
    """
    Sinusoidal time embeddings for diffusion timesteps
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """
    Residual block with time embedding
    """
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.GroupNorm(32, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        )

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )

        self.conv2 = nn.Sequential(
            nn.GroupNorm(32, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        )

        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)

        # Add time embedding
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None, None]

        h = self.conv2(h)

        return h + self.residual_conv(x)


class AttentionBlock(nn.Module):
    """
    Self-attention block for spatial features
    """
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels

        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        residual = x

        x = self.norm(x)
        qkv = self.qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=1)

        # Reshape for attention
        q = q.reshape(b, c, h * w).transpose(1, 2)
        k = k.reshape(b, c, h * w).transpose(1, 2)
        v = v.reshape(b, c, h * w).transpose(1, 2)

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(c)
        attn = torch.bmm(q, k.transpose(1, 2)) * scale
        attn = F.softmax(attn, dim=-1)

        out = torch.bmm(attn, v)
        out = out.transpose(1, 2).reshape(b, c, h, w)
        out = self.proj(out)

        return out + residual


class UNet(nn.Module):
    """
    U-Net architecture for diffusion model
    """
    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.config = config

        time_emb_dim = config.model_channels * 4

        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(config.model_channels),
            nn.Linear(config.model_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )

        # Initial convolution
        self.conv_in = nn.Conv2d(
            config.image_channels,
            config.model_channels,
            kernel_size=3,
            padding=1
        )

        # Downsampling
        self.down_blocks = nn.ModuleList()
        channels = [config.model_channels]
        in_ch = config.model_channels

        for i, mult in enumerate(config.channel_multipliers):
            out_ch = config.model_channels * mult

            for _ in range(config.num_res_blocks):
                self.down_blocks.append(ResidualBlock(in_ch, out_ch, time_emb_dim))
                in_ch = out_ch
                channels.append(in_ch)

            # Add downsampling except for last block
            if i < len(config.channel_multipliers) - 1:
                self.down_blocks.append(nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=2, padding=1))
                channels.append(in_ch)

        # Middle
        self.mid_block1 = ResidualBlock(in_ch, in_ch, time_emb_dim)
        self.mid_attn = AttentionBlock(in_ch)
        self.mid_block2 = ResidualBlock(in_ch, in_ch, time_emb_dim)

        # Upsampling
        self.up_blocks = nn.ModuleList()

        for i, mult in enumerate(reversed(config.channel_multipliers)):
            out_ch = config.model_channels * mult

            for j in range(config.num_res_blocks + 1):
                skip_ch = channels.pop()
                self.up_blocks.append(ResidualBlock(in_ch + skip_ch, out_ch, time_emb_dim))
                in_ch = out_ch

            # Add upsampling except for last block
            if i < len(config.channel_multipliers) - 1:
                self.up_blocks.append(nn.ConvTranspose2d(in_ch, in_ch, kernel_size=4, stride=2, padding=1))

        # Output
        self.conv_out = nn.Sequential(
            nn.GroupNorm(32, in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, config.image_channels, kernel_size=3, padding=1)
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            x: Noisy images [batch, channels, height, width]
            t: Timesteps [batch]

        Returns:
            Predicted noise [batch, channels, height, width]
        """
        # Time embedding
        time_emb = self.time_mlp(t)

        # Initial conv
        h = self.conv_in(x)

        # Store skip connections
        skips = [h]

        # Downsampling
        for block in self.down_blocks:
            if isinstance(block, ResidualBlock):
                h = block(h, time_emb)
            else:  # Downsampling layer
                h = block(h)
            skips.append(h)

        # Middle
        h = self.mid_block1(h, time_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, time_emb)

        # Upsampling
        for block in self.up_blocks:
            if isinstance(block, ResidualBlock):
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                h = block(h, time_emb)
            else:  # Upsampling layer
                h = block(h)

        # Output
        return self.conv_out(h)


class DiffusionModel(nn.Module):
    """
    Complete DDPM model with noise scheduler
    """
    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.config = config
        self.model = UNet(config)

        # Precompute diffusion schedule
        self.register_buffer('betas', self._linear_beta_schedule())
        self.register_buffer('alphas', 1.0 - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=0))
        self.register_buffer('alphas_cumprod_prev', F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0))

        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - self.alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas', torch.sqrt(1.0 / self.alphas))

        posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)

    def _linear_beta_schedule(self) -> torch.Tensor:
        """Linear beta schedule"""
        return torch.linspace(
            self.config.beta_start,
            self.config.beta_end,
            self.config.timesteps
        )

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
        """
        Forward diffusion process: add noise to images

        Args:
            x_start: Clean images [batch, channels, height, width]
            t: Timesteps [batch]
            noise: Optional pre-generated noise

        Returns:
            Noisy images at timestep t
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_sample(self, x: torch.Tensor, t: int) -> torch.Tensor:
        """
        Single denoising step

        Args:
            x: Noisy image
            t: Current timestep

        Returns:
            Denoised image at timestep t-1
        """
        betas_t = self.betas[t]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t]
        sqrt_recip_alphas_t = self.sqrt_recip_alphas[t]

        # Predict noise
        t_tensor = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
        predicted_noise = self.model(x, t_tensor)

        # Denoise
        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )

        if t == 0:
            return model_mean
        else:
            posterior_variance_t = self.posterior_variance[t]
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def sample(self, batch_size: int, device: str = "mps") -> torch.Tensor:
        """
        Generate images by sampling from noise

        Args:
            batch_size: Number of images to generate
            device: Device to generate on

        Returns:
            Generated images [batch_size, channels, height, width]
        """
        shape = (batch_size, self.config.image_channels, self.config.image_size, self.config.image_size)
        img = torch.randn(shape, device=device)

        # Reverse diffusion process
        for t in reversed(range(self.config.timesteps)):
            img = self.p_sample(img, t)

        return img

    def loss_function(self, x_start: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Compute diffusion loss

        Args:
            x_start: Clean images

        Returns:
            loss: MSE between predicted and actual noise
            loss_dict: Dictionary with loss info
        """
        batch_size = x_start.shape[0]
        device = x_start.device

        # Random timesteps
        t = torch.randint(0, self.config.timesteps, (batch_size,), device=device).long()

        # Generate noise
        noise = torch.randn_like(x_start)

        # Add noise to images
        x_noisy = self.q_sample(x_start, t, noise)

        # Predict noise
        predicted_noise = self.model(x_noisy, t)

        # MSE loss
        loss = F.mse_loss(predicted_noise, noise)

        loss_dict = {
            'total_loss': loss.item()
        }

        return loss, loss_dict


def create_diffusion_model(
    image_size: int = 256,
    image_channels: int = 3,
    timesteps: int = 1000,
    model_channels: int = 128
) -> DiffusionModel:
    """
    Factory function to create a Diffusion model

    Args:
        image_size: Size of input images
        image_channels: Number of channels
        timesteps: Number of diffusion steps
        model_channels: Base number of channels in U-Net

    Returns:
        DiffusionModel instance
    """
    config = DiffusionConfig(
        image_size=image_size,
        image_channels=image_channels,
        timesteps=timesteps,
        model_channels=model_channels
    )
    return DiffusionModel(config)
