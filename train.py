"""
Training script for VAE and Diffusion models
Optimized for Apple Silicon M2 Pro
"""

import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from pathlib import Path
import time
from typing import Optional
import json
from tqdm import tqdm
from PIL import Image
import torchvision.utils as vutils

from models import VAE, VAEConfig, DiffusionModel, DiffusionConfig
from data import get_dataloader
from config import TrainingConfig, get_config


class Trainer:
    """
    Trainer class for image generation models
    """

    def __init__(self, config: TrainingConfig):
        """
        Initialize trainer with configuration

        Args:
            config: Training configuration
        """
        self.config = config
        self.device = self._get_device()

        # Create directories
        Path(config.checkpoint_path).mkdir(parents=True, exist_ok=True)
        Path(config.log_path).mkdir(parents=True, exist_ok=True)
        Path(config.output_path).mkdir(parents=True, exist_ok=True)

        # Save config
        self._save_config()

        # Initialize model
        print(f"\n{'='*60}")
        print(f"Initializing {config.model_type.upper()} model")
        print(f"{'='*60}\n")
        self.model = self._create_model()
        self.model.to(self.device)

        # Count parameters
        num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Model parameters: {num_params:,}")

        # Load data
        print(f"\n{'='*60}")
        print(f"Loading dataset: {config.dataset_name}")
        print(f"{'='*60}\n")
        self.dataloader, self.num_samples = get_dataloader(
            dataset_name=config.dataset_name,
            root=config.dataset_root,
            image_size=config.image_size,
            batch_size=config.batch_size,
            num_workers=config.num_workers
        )

        # Initialize optimizer
        self.optimizer = self._create_optimizer()

        # Initialize scheduler
        self.scheduler = self._create_scheduler() if config.use_scheduler else None

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        self.training_history = {
            'epoch': [],
            'loss': [],
            'learning_rate': []
        }

        # Resume from checkpoint if specified
        if config.resume_from:
            self._load_checkpoint(config.resume_from)

        print(f"\n{'='*60}")
        print(f"Training Configuration")
        print(f"{'='*60}")
        print(f"Device: {self.device}")
        print(f"Model: {config.model_type}")
        print(f"Dataset: {config.dataset_name} ({self.num_samples} images)")
        print(f"Batch size: {config.batch_size}")
        print(f"Epochs: {config.num_epochs}")
        print(f"Learning rate: {config.learning_rate}")
        print(f"Image size: {config.image_size}x{config.image_size}")
        print(f"{'='*60}\n")

    def _get_device(self) -> str:
        """Determine best available device"""
        if self.config.device == "mps" and torch.backends.mps.is_available():
            return "mps"
        elif self.config.device == "cuda" and torch.cuda.is_available():
            return "cuda"
        else:
            print("Warning: Falling back to CPU")
            return "cpu"

    def _create_model(self) -> nn.Module:
        """Create model based on config"""
        if self.config.model_type == "vae":
            config = VAEConfig(
                image_size=self.config.image_size,
                image_channels=self.config.image_channels,
                latent_dim=self.config.vae_latent_dim,
                hidden_dims=self.config.vae_hidden_dims,
                beta=self.config.vae_beta
            )
            return VAE(config)
        elif self.config.model_type == "diffusion":
            config = DiffusionConfig(
                image_size=self.config.image_size,
                image_channels=self.config.image_channels,
                timesteps=self.config.diffusion_timesteps,
                model_channels=self.config.diffusion_model_channels,
                channel_multipliers=self.config.diffusion_channel_multipliers
            )
            return DiffusionModel(config)
        else:
            raise ValueError(f"Unknown model type: {self.config.model_type}")

    def _create_optimizer(self):
        """Create optimizer"""
        if self.config.optimizer == "adam":
            return Adam(
                self.model.parameters(),
                lr=self.config.learning_rate,
                betas=self.config.betas,
                weight_decay=self.config.weight_decay
            )
        elif self.config.optimizer == "adamw":
            return AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                betas=self.config.betas,
                weight_decay=self.config.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")

    def _create_scheduler(self):
        """Create learning rate scheduler"""
        if self.config.scheduler_type == "cosine":
            return CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.num_epochs,
                eta_min=self.config.learning_rate * 0.01
            )
        elif self.config.scheduler_type == "step":
            return StepLR(
                self.optimizer,
                step_size=self.config.num_epochs // 3,
                gamma=0.1
            )
        elif self.config.scheduler_type == "plateau":
            return ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=5
            )
        else:
            raise ValueError(f"Unknown scheduler: {self.config.scheduler_type}")

    def _save_config(self):
        """Save configuration to JSON"""
        config_dict = {
            k: v if not isinstance(v, tuple) else list(v)
            for k, v in vars(self.config).items()
        }
        config_path = Path(self.config.checkpoint_path) / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)

    def train_epoch(self) -> float:
        """
        Train for one epoch

        Returns:
            Average loss for the epoch
        """
        self.model.train()
        epoch_loss = 0.0
        num_batches = len(self.dataloader)

        pbar = tqdm(self.dataloader, desc=f"Epoch {self.current_epoch+1}/{self.config.num_epochs}")

        for batch_idx, batch in enumerate(pbar):
            # Get images (handle both tuple and tensor returns)
            if isinstance(batch, (list, tuple)):
                images = batch[0]
            else:
                images = batch

            images = images.to(self.device)

            # Forward pass
            if self.config.model_type == "vae":
                recon, mu, logvar = self.model(images)
                loss, loss_dict = self.model.loss_function(recon, images, mu, logvar)
            else:  # diffusion
                loss, loss_dict = self.model.loss_function(images)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if self.config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip
                )

            self.optimizer.step()

            # Update metrics
            epoch_loss += loss.item()
            self.global_step += 1

            # Logging
            if batch_idx % self.config.log_every == 0:
                pbar.set_postfix(loss_dict)

            # Memory cleanup for MPS
            if self.device == "mps" and batch_idx % 10 == 0:
                torch.mps.empty_cache()

        return epoch_loss / num_batches

    @torch.no_grad()
    def generate_samples(self, num_samples: Optional[int] = None):
        """
        Generate and save sample images

        Args:
            num_samples: Number of samples to generate
        """
        self.model.eval()

        if num_samples is None:
            num_samples = self.config.num_samples

        print(f"\nGenerating {num_samples} samples...")

        # Generate samples
        samples = self.model.sample(num_samples, device=self.device)

        # Denormalize from [-1, 1] to [0, 1]
        samples = (samples + 1) / 2.0
        samples = torch.clamp(samples, 0, 1)

        # Save grid
        grid = vutils.make_grid(samples, nrow=int(num_samples**0.5), padding=2, normalize=False)
        grid_np = grid.permute(1, 2, 0).cpu().numpy()

        # Save image
        output_path = Path(self.config.output_path) / f"samples_epoch_{self.current_epoch:04d}.png"
        grid_pil = Image.fromarray((grid_np * 255).astype('uint8'))
        grid_pil.save(output_path)

        print(f"Samples saved to {output_path}")

    def save_checkpoint(self, is_best: bool = False):
        """
        Save model checkpoint

        Args:
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_loss': self.best_loss,
            'config': vars(self.config),
            'training_history': self.training_history
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        # Save latest checkpoint
        checkpoint_path = Path(self.config.checkpoint_path) / "latest.pt"
        torch.save(checkpoint, checkpoint_path)

        # Save best checkpoint
        if is_best:
            best_path = Path(self.config.checkpoint_path) / "best.pt"
            torch.save(checkpoint, best_path)
            print(f"✅ Best model saved (loss: {self.best_loss:.4f})")

        # Save epoch checkpoint
        if (self.current_epoch + 1) % self.config.save_every == 0:
            epoch_path = Path(self.config.checkpoint_path) / f"checkpoint_epoch_{self.current_epoch+1:04d}.pt"
            torch.save(checkpoint, epoch_path)

    def _load_checkpoint(self, checkpoint_path: str):
        """
        Load checkpoint and resume training

        Args:
            checkpoint_path: Path to checkpoint file
        """
        print(f"Loading checkpoint from {checkpoint_path}...")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_loss = checkpoint['best_loss']
        self.training_history = checkpoint.get('training_history', self.training_history)

        print(f"✅ Resumed from epoch {self.current_epoch}")

    def train(self):
        """
        Main training loop
        """
        print(f"\n{'='*60}")
        print("Starting Training")
        print(f"{'='*60}\n")

        start_time = time.time()

        for epoch in range(self.current_epoch, self.config.num_epochs):
            self.current_epoch = epoch

            # Train one epoch
            avg_loss = self.train_epoch()

            # Update learning rate
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(avg_loss)
                else:
                    self.scheduler.step()

            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']

            # Update history
            self.training_history['epoch'].append(epoch)
            self.training_history['loss'].append(avg_loss)
            self.training_history['learning_rate'].append(current_lr)

            # Print epoch summary
            print(f"\nEpoch {epoch+1}/{self.config.num_epochs}")
            print(f"Loss: {avg_loss:.4f} | LR: {current_lr:.6f}")

            # Check if best model
            is_best = avg_loss < self.best_loss
            if is_best:
                self.best_loss = avg_loss

            # Save checkpoint
            self.save_checkpoint(is_best=is_best)

            # Generate samples
            if (epoch + 1) % self.config.save_samples_every == 0:
                self.generate_samples()

        # Training complete
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print("Training Complete!")
        print(f"{'='*60}")
        print(f"Total time: {total_time/3600:.2f} hours")
        print(f"Best loss: {self.best_loss:.4f}")
        print(f"Checkpoints saved to: {self.config.checkpoint_path}")
        print(f"Samples saved to: {self.config.output_path}")
        print(f"{'='*60}\n")

        # Generate final samples
        print("Generating final samples...")
        self.generate_samples(num_samples=64)


def main():
    """
    Main entry point for training
    """
    import argparse

    parser = argparse.ArgumentParser(description="Train image generation models")
    parser.add_argument('--config', type=str, default='default',
                        help='Config name or "default" (vae_celeba_256, diffusion_cifar10_256, test, etc.)')
    parser.add_argument('--model', type=str, choices=['vae', 'diffusion'],
                        help='Model type (overrides config)')
    parser.add_argument('--dataset', type=str,
                        help='Dataset name or path (overrides config)')
    parser.add_argument('--batch_size', type=int,
                        help='Batch size (overrides config)')
    parser.add_argument('--epochs', type=int,
                        help='Number of epochs (overrides config)')
    parser.add_argument('--lr', type=float,
                        help='Learning rate (overrides config)')
    parser.add_argument('--image_size', type=int,
                        help='Image size (overrides config)')
    parser.add_argument('--resume', type=str,
                        help='Path to checkpoint to resume from')

    args = parser.parse_args()

    # Get base config
    config = get_config(args.config)

    # Override with command line arguments
    if args.model:
        config.model_type = args.model
    if args.dataset:
        config.dataset_name = args.dataset
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.epochs:
        config.num_epochs = args.epochs
    if args.lr:
        config.learning_rate = args.lr
    if args.image_size:
        config.image_size = args.image_size
    if args.resume:
        config.resume_from = args.resume

    # Create trainer and start training
    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
