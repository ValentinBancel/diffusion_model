# Guide d'Entraînement - Photo Gen

Ce guide explique comment entraîner vos propres modèles de génération d'images (VAE et Diffusion) et générer des images avec eux.

## Table des Matières

1. [Architecture du Projet](#architecture-du-projet)
2. [Installation](#installation)
3. [Préparation des Données](#préparation-des-données)
4. [Entraînement](#entraînement)
5. [Génération d'Images](#génération-dimages)
6. [Configurations Prédéfinies](#configurations-prédéfinies)
7. [Paramètres Avancés](#paramètres-avancés)

---

## Architecture du Projet

```
photo_gen/
├── models/
│   ├── __init__.py
│   ├── vae.py              # Architecture VAE
│   └── diffusion.py        # Architecture DDPM
├── data/
│   ├── __init__.py
│   └── dataset_loader.py   # Chargement des datasets
├── datasets/               # Datasets téléchargés (gitignored)
├── checkpoints/            # Checkpoints des modèles (gitignored)
├── logs/                   # Logs d'entraînement (gitignored)
├── generated_images/       # Images générées pendant training (gitignored)
├── config.py              # Configurations d'entraînement
├── train.py               # Script d'entraînement principal
├── generate_samples.py    # Script de génération
├── generator.py           # Générateurs (Stable Diffusion + Custom)
└── app.py                 # Interface Gradio
```

---

## Installation

### 1. Installer les dépendances

```bash
# Si ce n'est pas déjà fait
uv sync
```

Cela installera toutes les dépendances nécessaires incluant :
- PyTorch (avec support MPS pour Apple Silicon)
- torchvision
- tqdm (barres de progression)
- matplotlib (visualisation)

### 2. Vérifier l'installation

```bash
uv run python -c "import torch; print(f'MPS disponible: {torch.backends.mps.is_available()}')"
```

Devrait afficher `MPS disponible: True` sur Apple Silicon.

---

## Préparation des Données

### Option 1: Datasets Publics (Recommandé pour débuter)

#### CelebA (Visages de célébrités)
```bash
# Le dataset sera téléchargé automatiquement lors du premier entraînement
# Taille: ~1.4 GB, 202,599 images
uv run python train.py --config vae_celeba_256
```

#### CIFAR-10 (Objets 32x32)
```bash
# Petit dataset parfait pour tester
# Taille: ~170 MB, 50,000 images
uv run python train.py --config vae_cifar10_256
```

### Option 2: Dataset Custom (Vos propres images)

#### Structure recommandée
```
datasets/my_dataset/
├── image001.jpg
├── image002.jpg
├── image003.jpg
└── ...
```

Ou avec sous-dossiers :
```
datasets/my_dataset/
├── category1/
│   ├── img1.jpg
│   └── img2.jpg
└── category2/
    ├── img3.jpg
    └── img4.jpg
```

#### Recommandations pour votre dataset
- **Minimum**: 1,000 images (plus c'est mieux)
- **Optimal**: 10,000+ images pour VAE, 100,000+ pour Diffusion
- **Formats supportés**: .jpg, .jpeg, .png, .bmp
- **Résolution**: Sera redimensionnée automatiquement
- **Qualité**: Plus les images sont de bonne qualité, meilleur sera le résultat

---

## Entraînement

### Démarrage Rapide

#### 1. Test Rapide (CIFAR-10, 2 epochs)
```bash
uv run python train.py --config test
```
Durée: ~10-15 minutes sur M2 Pro

#### 2. VAE sur CelebA (Recommandé)
```bash
uv run python train.py --config vae_celeba_256
```
Durée: ~4-6 heures pour 50 epochs

#### 3. Diffusion sur CIFAR-10
```bash
uv run python train.py --config diffusion_cifar10_256
```
Durée: ~12-24 heures pour 200 epochs

### Entraînement avec Dataset Custom

```bash
uv run python train.py \
  --model vae \
  --dataset ./datasets/my_dataset \
  --image_size 256 \
  --batch_size 32 \
  --epochs 100 \
  --lr 0.0001
```

### Paramètres de la ligne de commande

```bash
uv run python train.py \
  --config vae_celeba_256 \      # Configuration prédéfinie
  --model vae \                   # Type: vae ou diffusion
  --dataset celeba \              # Dataset: celeba, cifar10, ou chemin
  --batch_size 32 \               # Taille du batch (réduire si OOM)
  --epochs 100 \                  # Nombre d'epochs
  --lr 0.0001 \                   # Learning rate
  --image_size 256 \              # Taille des images
  --resume ./checkpoints/.../latest.pt  # Reprendre depuis checkpoint
```

### Surveiller l'entraînement

Le script affiche en temps réel :
- Barre de progression par epoch
- Loss (reconstruction + KL pour VAE, MSE pour Diffusion)
- Learning rate
- Temps estimé

```
Epoch 1/50
100%|████████| 6312/6312 [12:34<00:00, 8.36it/s, recon_loss=0.0234, kl_loss=12.45]

Epoch 1/50
Loss: 0.0245 | LR: 0.000100
✅ Best model saved (loss: 0.0245)
```

### Checkpoints sauvegardés

```
checkpoints/experiment_001/
├── config.json            # Configuration utilisée
├── latest.pt              # Dernier checkpoint
├── best.pt                # Meilleur checkpoint (selon loss)
└── checkpoint_epoch_0050.pt  # Checkpoint périodique
```

### Images générées pendant l'entraînement

```
generated_images/experiment_001/
├── samples_epoch_0001.png
├── samples_epoch_0002.png
└── ...
```

---

## Génération d'Images

### Avec le script de génération

```bash
# Générer 16 images
uv run python generate_samples.py ./checkpoints/experiment_001

# Générer 64 images avec seed
uv run python generate_samples.py ./checkpoints/experiment_001 \
  --num_images 64 \
  --seed 42 \
  --output ./my_samples
```

### Avec Python (programmatique)

```python
from generator import CustomImageGenerator

# Charger le modèle
generator = CustomImageGenerator(
    checkpoint_path="./checkpoints/experiment_001"
)

# Générer des images
images = generator.generate(num_images=16, seed=42)

# Sauvegarder
for i, img in enumerate(images):
    img.save(f"sample_{i}.png")
```

### Intégration dans Gradio

Vous pouvez modifier `app.py` pour utiliser vos modèles custom :

```python
from generator import CustomImageGenerator

# Dans create_interface()
custom_gen = CustomImageGenerator(
    checkpoint_path="./checkpoints/experiment_001"
)

def generate_custom(num_images):
    return custom_gen.generate(num_images=num_images)
```

---

## Configurations Prédéfinies

### VAE Configurations

#### `vae_celeba_256` (Recommandé pour visages)
- Dataset: CelebA
- Image size: 256x256
- Latent dim: 256
- Batch size: 32
- Epochs: 50
- Durée: ~4-6h sur M2 Pro

#### `vae_cifar10_256` (Bon pour débuter)
- Dataset: CIFAR-10
- Image size: 256x256 (upscale de 32x32)
- Latent dim: 128
- Batch size: 64
- Epochs: 100
- Durée: ~2-3h sur M2 Pro

### Diffusion Configurations

#### `diffusion_celeba_256`
- Dataset: CelebA
- Image size: 256x256
- Timesteps: 1000
- Model channels: 128
- Batch size: 16 (plus gourmand en mémoire)
- Epochs: 200
- Durée: ~24-48h sur M2 Pro

#### `diffusion_cifar10_256`
- Dataset: CIFAR-10
- Image size: 256x256
- Timesteps: 1000
- Batch size: 32
- Epochs: 200
- Durée: ~12-24h sur M2 Pro

### Test Configuration

#### `test` (Debug et validation)
- Model: VAE
- Dataset: CIFAR-10
- Image size: 64x64
- Batch size: 16
- Epochs: 2
- Durée: ~10 minutes

---

## Paramètres Avancés

### Personnaliser une configuration

Éditez `config.py` pour créer votre propre configuration :

```python
MY_CUSTOM_CONFIG = TrainingConfig(
    model_type="vae",                  # "vae" ou "diffusion"
    image_size=256,                    # Taille des images
    image_channels=3,                  # RGB

    # VAE specific
    vae_latent_dim=256,                # Dimension latente
    vae_beta=1.0,                      # Beta-VAE weight

    # Dataset
    dataset_name="./my_dataset",       # Chemin ou nom
    batch_size=32,                     # Ajuster selon RAM

    # Training
    num_epochs=100,
    learning_rate=1e-4,

    # Optimizer
    optimizer="adam",                  # "adam" ou "adamw"
    use_scheduler=True,
    scheduler_type="cosine",           # "cosine", "step", "plateau"

    # Checkpointing
    save_every=5,                      # Sauvegarder tous les N epochs
    save_samples_every=1,              # Générer samples tous les N epochs

    experiment_name="my_experiment"
)
```

### Ajuster pour la mémoire

Si vous rencontrez des erreurs "out of memory" :

```bash
# Réduire le batch size
uv run python train.py --config vae_celeba_256 --batch_size 16

# Réduire la taille des images
uv run python train.py --config vae_celeba_256 --image_size 128

# Pour Diffusion, réduire les channels
# Éditer config.py et réduire diffusion_model_channels à 64
```

### Optimiser pour la vitesse

```python
# Dans config.py
config.num_workers = 8  # Plus de workers pour data loading
config.batch_size = 64  # Plus grand batch (si mémoire OK)
```

### Reprendre l'entraînement

```bash
uv run python train.py \
  --config vae_celeba_256 \
  --resume ./checkpoints/experiment_001/latest.pt
```

---

## Comparaison VAE vs Diffusion

### VAE (Variational AutoEncoder)

**Avantages:**
- Entraînement rapide (quelques heures)
- Génération très rapide (< 1 seconde)
- Bon espace latent pour interpolation
- Fonctionne bien avec datasets moyens (1k-10k images)

**Inconvénients:**
- Images parfois un peu floues
- Qualité inférieure aux Diffusion models

**Recommandé pour:**
- Premiers tests
- Datasets < 50k images
- Besoin de génération rapide
- Exploration de l'espace latent

### Diffusion Model (DDPM)

**Avantages:**
- Très haute qualité d'images
- Excellent pour détails fins
- État de l'art en génération

**Inconvénients:**
- Entraînement très long (jours)
- Génération lente (plusieurs secondes)
- Nécessite beaucoup de données (100k+ idéalement)
- Plus gourmand en mémoire

**Recommandé pour:**
- Qualité maximale
- Grands datasets (50k+ images)
- Pas de contrainte de temps

---

## Datasets Recommandés

### Pour Visages
- **CelebA**: 202k visages alignés (inclus)
- **FFHQ**: 70k visages haute qualité (téléchargement manuel)

### Pour Objets/Scènes
- **CIFAR-10**: 50k images 32x32, 10 classes (inclus)
- **ImageNet**: Millions d'images (téléchargement manuel)

### Vos propres images
- Collectez au moins 1,000 images similaires
- Nettoyez (supprimez mauvaises images)
- Résolution raisonnable (512x512+ si possible)
- Cohérence importante (même style/sujet)

---

## Troubleshooting

### Erreur "MPS backend out of memory"
```bash
# Solution 1: Réduire batch size
--batch_size 16

# Solution 2: Réduire image size
--image_size 128

# Solution 3: Utiliser CPU (très lent)
# Modifier config.py: config.device = "cpu"
```

### Images de mauvaise qualité
- Augmenter le nombre d'epochs
- Vérifier la qualité du dataset
- Augmenter la taille du dataset
- Pour VAE: ajuster vae_beta (essayer 0.5 ou 2.0)
- Pour Diffusion: augmenter timesteps

### Training trop lent
- Augmenter batch_size (si mémoire OK)
- Utiliser image_size plus petite (128 au lieu de 256)
- Augmenter num_workers
- Vérifier que MPS est activé

### Loss ne descend pas
- Réduire learning_rate (essayer 5e-5)
- Vérifier les données (preview avec `preview_batch()`)
- Essayer un autre optimizer (adamw au lieu de adam)
- Augmenter warmup_epochs

---

## Ressources Supplémentaires

- **VAE Paper**: [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)
- **DDPM Paper**: [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- **PyTorch MPS**: [Documentation officielle](https://pytorch.org/docs/stable/notes/mps.html)

---

## Exemples de Commandes Complètes

### Entraînement VAE sur dataset custom
```bash
uv run python train.py \
  --model vae \
  --dataset ./datasets/my_images \
  --image_size 256 \
  --batch_size 32 \
  --epochs 100 \
  --lr 0.0001
```

### Entraînement Diffusion sur CelebA
```bash
uv run python train.py \
  --config diffusion_celeba_256 \
  --batch_size 8
```

### Reprendre entraînement
```bash
uv run python train.py \
  --config vae_celeba_256 \
  --resume ./checkpoints/vae_celeba_256/latest.pt
```

### Génération d'images
```bash
uv run python generate_samples.py \
  ./checkpoints/vae_celeba_256 \
  --num_images 64 \
  --output ./my_samples \
  --seed 42
```
