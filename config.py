"""
Configuration file for training parameters
"""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class TrainingConfig:
    """
    Training configuration with all hyperparameters
    """
    # Model settings
    model_type: str = "vae"  # "vae" or "diffusion"
    image_size: int = 256
    image_channels: int = 3

    # VAE specific
    vae_latent_dim: int = 256
    vae_hidden_dims: Tuple[int, ...] = (32, 64, 128, 256, 512)
    vae_beta: float = 1.0

    # Diffusion specific
    diffusion_timesteps: int = 1000
    diffusion_model_channels: int = 128
    diffusion_channel_multipliers: Tuple[int, ...] = (1, 2, 2, 4)

    # Dataset settings
    dataset_name: str = "celeba"  # "celeba", "cifar10", "imagenet", or path to custom
    dataset_root: str = "./datasets"
    batch_size: int = 32
    num_workers: int = 4

    # Training settings
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    gradient_clip: float = 1.0

    # Optimizer settings
    optimizer: str = "adam"  # "adam" or "adamw"
    betas: Tuple[float, float] = (0.9, 0.999)

    # Learning rate scheduler
    use_scheduler: bool = True
    scheduler_type: str = "cosine"  # "cosine", "step", or "plateau"
    warmup_epochs: int = 5

    # Device settings
    device: str = "mps"  # "mps", "cuda", or "cpu"
    mixed_precision: bool = False  # Not well supported on MPS yet

    # Checkpointing
    save_every: int = 5  # Save checkpoint every N epochs
    checkpoint_dir: str = "./checkpoints"
    resume_from: str = ""  # Path to checkpoint to resume from

    # Logging
    log_every: int = 100  # Log every N batches
    log_dir: str = "./logs"
    save_samples_every: int = 1  # Generate samples every N epochs
    num_samples: int = 16  # Number of samples to generate

    # Output
    output_dir: str = "./generated_images"
    experiment_name: str = "experiment_001"

    def __post_init__(self):
        """Validate configuration"""
        assert self.model_type in ["vae", "diffusion"], f"Invalid model_type: {self.model_type}"
        assert self.image_size > 0 and self.image_size % 8 == 0, "image_size must be positive and divisible by 8"
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.num_epochs > 0, "num_epochs must be positive"
        assert self.learning_rate > 0, "learning_rate must be positive"

    @property
    def checkpoint_path(self) -> str:
        """Get checkpoint directory for this experiment"""
        return f"{self.checkpoint_dir}/{self.experiment_name}"

    @property
    def log_path(self) -> str:
        """Get log directory for this experiment"""
        return f"{self.log_dir}/{self.experiment_name}"

    @property
    def output_path(self) -> str:
        """Get output directory for this experiment"""
        return f"{self.output_dir}/{self.experiment_name}"


# Predefined configurations for common use cases

VAE_CELEBA_256 = TrainingConfig(
    model_type="vae",
    image_size=256,
    dataset_name="celeba",
    batch_size=32,
    num_epochs=50,
    learning_rate=1e-4,
    vae_latent_dim=256,
    vae_beta=1.0,
    experiment_name="vae_celeba_256"
)

VAE_CIFAR10_256 = TrainingConfig(
    model_type="vae",
    image_size=256,
    dataset_name="cifar10",
    batch_size=64,
    num_epochs=100,
    learning_rate=1e-4,
    vae_latent_dim=128,
    vae_beta=1.0,
    experiment_name="vae_cifar10_256"
)

DIFFUSION_CELEBA_256 = TrainingConfig(
    model_type="diffusion",
    image_size=256,
    dataset_name="celeba",
    batch_size=16,  # Diffusion needs more memory
    num_epochs=200,
    learning_rate=2e-5,
    diffusion_timesteps=1000,
    diffusion_model_channels=128,
    experiment_name="diffusion_celeba_256"
)

DIFFUSION_CIFAR10_256 = TrainingConfig(
    model_type="diffusion",
    image_size=256,
    dataset_name="cifar10",
    batch_size=32,
    num_epochs=200,
    learning_rate=2e-5,
    diffusion_timesteps=1000,
    diffusion_model_channels=128,
    experiment_name="diffusion_cifar10_256"
)

# Quick test configuration for debugging
TEST_CONFIG = TrainingConfig(
    model_type="vae",
    image_size=64,
    dataset_name="cifar10",
    batch_size=16,
    num_epochs=2,
    learning_rate=1e-4,
    vae_latent_dim=64,
    save_every=1,
    log_every=10,
    experiment_name="test_run"
)


def get_config(name: str = "default") -> TrainingConfig:
    """
    Get a predefined configuration by name

    Args:
        name: Configuration name

    Returns:
        TrainingConfig instance

    Available configs:
        - "vae_celeba_256": VAE on CelebA at 256x256
        - "vae_cifar10_256": VAE on CIFAR-10 at 256x256
        - "diffusion_celeba_256": Diffusion on CelebA at 256x256
        - "diffusion_cifar10_256": Diffusion on CIFAR-10 at 256x256
        - "test": Quick test configuration
        - "default": Default configuration
    """
    configs = {
        "vae_celeba_256": VAE_CELEBA_256,
        "vae_cifar10_256": VAE_CIFAR10_256,
        "diffusion_celeba_256": DIFFUSION_CELEBA_256,
        "diffusion_cifar10_256": DIFFUSION_CIFAR10_256,
        "test": TEST_CONFIG,
        "default": TrainingConfig()
    }

    if name not in configs:
        print(f"Warning: Unknown config '{name}', using default")
        return TrainingConfig()

    return configs[name]
