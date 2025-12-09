"""
Photo Gen - Image Generation with Deep Learning
Supports Stable Diffusion, VAE, and DDPM models
Optimized for Apple Silicon (M2 Pro)
"""

__version__ = "0.2.0"

from generator import ImageGenerator, CustomImageGenerator
from models import VAE, VAEConfig, DiffusionModel, DiffusionConfig

__all__ = [
    'ImageGenerator',
    'CustomImageGenerator',
    'VAE',
    'VAEConfig',
    'DiffusionModel',
    'DiffusionConfig'
]
