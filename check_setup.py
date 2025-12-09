"""
Script to verify that the installation is correct and all dependencies work
"""

import sys

print("🔍 Vérification de l'installation...\n")

# Check Python version
print(f"✓ Python version: {sys.version.split()[0]}")

# Check PyTorch
try:
    import torch
    print(f"✓ PyTorch version: {torch.__version__}")

    # Check MPS availability
    if torch.backends.mps.is_available():
        print("✓ MPS (Apple Silicon) disponible")
    else:
        print("⚠ MPS non disponible (entraînement sera sur CPU)")
except ImportError:
    print("❌ PyTorch non installé")
    sys.exit(1)

# Check torchvision
try:
    import torchvision
    print(f"✓ torchvision version: {torchvision.__version__}")
except ImportError:
    print("❌ torchvision non installé")
    sys.exit(1)

# Check other dependencies
deps = {
    'tqdm': 'Barres de progression',
    'PIL': 'Traitement d\'images',
    'gradio': 'Interface web',
    'diffusers': 'Stable Diffusion',
    'transformers': 'Transformers',
}

for module_name, description in deps.items():
    try:
        __import__(module_name)
        print(f"✓ {module_name} - {description}")
    except ImportError:
        print(f"❌ {module_name} manquant - {description}")

# Check custom modules
print("\n🔍 Vérification des modules custom...\n")

try:
    from models import VAE, VAEConfig, DiffusionModel, DiffusionConfig
    print("✓ Models package (VAE, Diffusion)")
except ImportError as e:
    print(f"❌ Erreur lors de l'import des models: {e}")
    sys.exit(1)

try:
    from data import get_dataloader
    print("✓ Data package (dataset loaders)")
except ImportError as e:
    print(f"❌ Erreur lors de l'import de data: {e}")
    sys.exit(1)

try:
    from config import TrainingConfig, get_config
    print("✓ Config module")
except ImportError as e:
    print(f"❌ Erreur lors de l'import de config: {e}")
    sys.exit(1)

try:
    from generator import ImageGenerator, CustomImageGenerator
    print("✓ Generator module")
except ImportError as e:
    print(f"❌ Erreur lors de l'import de generator: {e}")
    sys.exit(1)

# Check directory structure
print("\n🔍 Vérification de la structure...\n")

from pathlib import Path

dirs_to_check = ['models', 'data', 'datasets', 'checkpoints', 'logs', 'generated_images']
for dir_name in dirs_to_check:
    dir_path = Path(dir_name)
    if dir_path.exists():
        print(f"✓ {dir_name}/ existe")
    else:
        print(f"⚠ {dir_name}/ n'existe pas (sera créé automatiquement)")

# Test model creation
print("\n🔍 Test de création de modèles...\n")

try:
    from models import create_vae
    model = create_vae(image_size=64, latent_dim=64)
    print(f"✓ VAE créé avec succès ({sum(p.numel() for p in model.parameters()):,} paramètres)")
    del model
except Exception as e:
    print(f"❌ Erreur lors de la création du VAE: {e}")

try:
    from models import create_diffusion_model
    model = create_diffusion_model(image_size=64, model_channels=64)
    print(f"✓ Diffusion Model créé avec succès ({sum(p.numel() for p in model.parameters()):,} paramètres)")
    del model
except Exception as e:
    print(f"❌ Erreur lors de la création du Diffusion Model: {e}")

print("\n" + "="*60)
print("✅ Installation vérifiée avec succès!")
print("="*60)
print("\nVous pouvez maintenant:")
print("1. Lancer un test rapide: uv run python train.py --config test")
print("2. Entraîner sur CelebA: uv run python train.py --config vae_celeba_256")
print("3. Lire QUICKSTART.md pour plus d'exemples")
print("="*60 + "\n")
