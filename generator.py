"""
Image Generator optimized for Apple Silicon (M2 Pro)
Uses MPS acceleration and memory optimization techniques
Supports both Stable Diffusion and custom trained models (VAE/Diffusion)
"""

import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from typing import Optional, List, Union
import gc
import json
from pathlib import Path


class ImageGenerator:
    """
    Gère le pipeline de génération d'images avec optimisations Apple Silicon
    """

    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-2-1",
        use_float16: bool = True
    ):
        """
        Initialise le générateur avec optimisations MPS

        Args:
            model_id: ID du modèle HuggingFace à utiliser
            use_float16: Utiliser float16 pour économiser la mémoire
        """
        self.model_id = model_id
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.dtype = torch.float16 if use_float16 and self.device == "mps" else torch.float32
        self.pipe = None

        print(f"🔧 Device: {self.device}")
        print(f"🔧 Dtype: {self.dtype}")

    def load_model(self) -> None:
        """
        Charge le modèle avec optimisations mémoire pour M2 Pro
        """
        if self.pipe is not None:
            print("✅ Modèle déjà chargé")
            return

        print(f"⏳ Chargement du modèle {self.model_id}...")

        # Chargement du pipeline avec dtype optimisé
        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            use_safetensors=True
        )

        # Optimisations critiques pour Apple Silicon
        # 1. Déplacer vers MPS
        self.pipe = self.pipe.to(self.device)

        # 2. Attention slicing pour éviter OOM sur M2
        self.pipe.enable_attention_slicing()

        # 3. Scheduler optimisé (plus rapide)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )

        # 4. Désactiver la safety checker pour réduire l'empreinte mémoire
        self.pipe.safety_checker = None

        print("✅ Modèle chargé et optimisé pour M2 Pro")

    def generate(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        width: int = 512,
        height: int = 512,
        seed: Optional[int] = None
    ) -> List:
        """
        Génère une image à partir d'un prompt

        Args:
            prompt: Description textuelle de l'image
            negative_prompt: Éléments à éviter dans l'image
            num_inference_steps: Nombre d'étapes de diffusion (25-50 recommandé)
            guidance_scale: Force de guidance du prompt (7-12)
            width: Largeur de l'image (multiple de 8)
            height: Hauteur de l'image (multiple de 8)
            seed: Graine aléatoire pour reproductibilité

        Returns:
            Liste d'images générées
        """
        if self.pipe is None:
            self.load_model()

        # Gestion du seed
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        # Nettoyage mémoire avant génération
        if self.device == "mps":
            torch.mps.empty_cache()
        gc.collect()

        print(f"🎨 Génération : '{prompt[:50]}...'")

        # Génération avec gestion d'erreur
        try:
            with torch.inference_mode():
                result = self.pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    width=width,
                    height=height,
                    generator=generator
                )

            print("✅ Image générée avec succès")
            return result.images

        except Exception as e:
            print(f"❌ Erreur lors de la génération: {e}")
            raise

    def clear_cache(self) -> None:
        """
        Libère la mémoire (utile après plusieurs générations)
        """
        if self.device == "mps":
            torch.mps.empty_cache()
        gc.collect()
        print("🧹 Cache nettoyé")

    def unload_model(self) -> None:
        """
        Décharge le modèle de la mémoire
        """
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            self.clear_cache()
            print("🗑️  Modèle déchargé")


class CustomImageGenerator:
    """
    Generator for custom trained models (VAE or Diffusion)
    """

    def __init__(
        self,
        checkpoint_path: str,
        model_type: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize generator with a custom trained model

        Args:
            checkpoint_path: Path to checkpoint file (.pt) or checkpoint directory
            model_type: Type of model ("vae" or "diffusion"), auto-detected if None
            device: Device to use, auto-detected if None
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = None
        self.config = None
        self.model_type = model_type

        print(f"🔧 Device: {self.device}")
        print(f"📂 Loading from: {checkpoint_path}")

    def load_model(self) -> None:
        """
        Load the custom trained model
        """
        if self.model is not None:
            print("✅ Modèle déjà chargé")
            return

        print(f"⏳ Chargement du modèle custom...")

        # Determine checkpoint file
        if self.checkpoint_path.is_dir():
            checkpoint_file = self.checkpoint_path / "best.pt"
            if not checkpoint_file.exists():
                checkpoint_file = self.checkpoint_path / "latest.pt"
            if not checkpoint_file.exists():
                raise FileNotFoundError(f"No checkpoint found in {self.checkpoint_path}")
        else:
            checkpoint_file = self.checkpoint_path

        # Load checkpoint
        checkpoint = torch.load(checkpoint_file, map_location=self.device)

        # Load config
        if 'config' in checkpoint:
            self.config = checkpoint['config']
        else:
            # Try to load from config.json
            config_file = self.checkpoint_path.parent / "config.json" if self.checkpoint_path.is_file() else self.checkpoint_path / "config.json"
            if config_file.exists():
                with open(config_file) as f:
                    self.config = json.load(f)
            else:
                raise ValueError("No config found in checkpoint or directory")

        # Detect model type
        if self.model_type is None:
            self.model_type = self.config.get('model_type', 'vae')

        print(f"🔍 Model type: {self.model_type}")

        # Create model
        if self.model_type == "vae":
            from models import VAE, VAEConfig

            model_config = VAEConfig(
                image_size=self.config['image_size'],
                image_channels=self.config['image_channels'],
                latent_dim=self.config['vae_latent_dim'],
                hidden_dims=tuple(self.config['vae_hidden_dims']),
                beta=self.config['vae_beta']
            )
            self.model = VAE(model_config)

        elif self.model_type == "diffusion":
            from models import DiffusionModel, DiffusionConfig

            model_config = DiffusionConfig(
                image_size=self.config['image_size'],
                image_channels=self.config['image_channels'],
                timesteps=self.config['diffusion_timesteps'],
                model_channels=self.config['diffusion_model_channels'],
                channel_multipliers=tuple(self.config['diffusion_channel_multipliers'])
            )
            self.model = DiffusionModel(model_config)

        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        print("✅ Modèle custom chargé avec succès")

    def generate(
        self,
        num_images: int = 1,
        seed: Optional[int] = None
    ) -> List:
        """
        Generate images using the custom model

        Args:
            num_images: Number of images to generate
            seed: Random seed for reproducibility

        Returns:
            List of PIL images
        """
        if self.model is None:
            self.load_model()

        # Set seed
        if seed is not None:
            torch.manual_seed(seed)
            if self.device == "mps":
                torch.mps.manual_seed(seed)

        # Clean memory
        if self.device == "mps":
            torch.mps.empty_cache()
        gc.collect()

        print(f"🎨 Génération de {num_images} images...")

        # Generate
        with torch.inference_mode():
            samples = self.model.sample(num_images, device=self.device)

        # Denormalize from [-1, 1] to [0, 1]
        samples = (samples + 1) / 2.0
        samples = torch.clamp(samples, 0, 1)

        # Convert to PIL images
        from PIL import Image
        images = []
        for i in range(num_images):
            img_tensor = samples[i].cpu()
            img_np = img_tensor.permute(1, 2, 0).numpy()
            img_np = (img_np * 255).astype('uint8')
            images.append(Image.fromarray(img_np))

        print("✅ Images générées avec succès")
        return images

    def clear_cache(self) -> None:
        """
        Libère la mémoire
        """
        if self.device == "mps":
            torch.mps.empty_cache()
        gc.collect()
        print("🧹 Cache nettoyé")

    def unload_model(self) -> None:
        """
        Décharge le modèle de la mémoire
        """
        if self.model is not None:
            del self.model
            self.model = None
            self.clear_cache()
            print("🗑️  Modèle déchargé")
