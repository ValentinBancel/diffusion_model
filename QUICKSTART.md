# Démarrage Rapide - Entraîner votre premier modèle

## En 3 commandes

### 1. Installer les dépendances (si pas déjà fait)
```bash
uv sync
```

### 2. Entraîner un modèle de test (10 minutes)
```bash
uv run python train.py --config test
```

Ce test va :
- Télécharger CIFAR-10 (~170 MB)
- Entraîner un petit VAE pendant 2 epochs
- Générer des images de test
- Sauvegarder le modèle dans `./checkpoints/test_run/`

### 3. Générer des images avec votre modèle
```bash
uv run python generate_samples.py ./checkpoints/test_run --num_images 16
```

Les images seront dans `./generated_samples/`

---

## Entraînement d'un vrai modèle

### VAE sur CelebA (visages de célébrités) - 4-6 heures

```bash
# Lancer l'entraînement
uv run python train.py --config vae_celeba_256

# Le dataset CelebA (~1.4 GB) sera téléchargé automatiquement
# L'entraînement prendra environ 4-6 heures sur M2 Pro
```

Pendant l'entraînement :
- Suivez la progression dans le terminal
- Des échantillons sont générés à chaque epoch dans `./generated_images/vae_celeba_256/`
- Les checkpoints sont sauvegardés dans `./checkpoints/vae_celeba_256/`

Après l'entraînement :
```bash
# Générer 64 images
uv run python generate_samples.py ./checkpoints/vae_celeba_256 --num_images 64
```

---

## Utiliser vos propres images

### 1. Préparez votre dataset
```bash
mkdir -p datasets/my_images
# Copiez vos images dans ce dossier (au moins 1000 recommandé)
```

### 2. Entraînez
```bash
uv run python train.py \
  --model vae \
  --dataset ./datasets/my_images \
  --image_size 256 \
  --batch_size 32 \
  --epochs 100
```

### 3. Générez
```bash
uv run python generate_samples.py ./checkpoints/default --num_images 64
```

---

## Configurations disponibles

### Tests rapides (minutes)
- `test` - Test rapide sur CIFAR-10 (10 minutes)

### VAE - Entraînement rapide, bonne qualité (heures)
- `vae_celeba_256` - Visages, 256x256 (4-6h)
- `vae_cifar10_256` - Objets, 256x256 (2-3h)

### Diffusion - Meilleure qualité, long (jours)
- `diffusion_celeba_256` - Visages, 256x256 (24-48h)
- `diffusion_cifar10_256` - Objets, 256x256 (12-24h)

---

## Interface Gradio (Stable Diffusion pré-entraîné)

L'interface web originale fonctionne toujours :

```bash
uv run python app.py
```

Ouvrez http://127.0.0.1:7860 pour utiliser Stable Diffusion.

---

## Structure des fichiers créés

Après entraînement, vous aurez :

```
checkpoints/
└── vae_celeba_256/
    ├── config.json              # Configuration utilisée
    ├── best.pt                  # Meilleur modèle
    ├── latest.pt                # Dernier checkpoint
    └── checkpoint_epoch_*.pt    # Checkpoints périodiques

generated_images/
└── vae_celeba_256/
    └── samples_epoch_*.png      # Échantillons générés pendant training

logs/
└── vae_celeba_256/
    └── (logs d'entraînement)
```

---

## Aide supplémentaire

- Lisez **TRAINING.md** pour le guide complet
- Paramètres détaillés dans **config.py**
- Exemples de code dans **generate_samples.py**

## Questions fréquentes

**Q: Combien d'images faut-il pour entraîner ?**
- Minimum: 1,000 images
- Bon: 10,000+ images
- Optimal: 100,000+ images

**Q: Combien de temps prend l'entraînement ?**
- VAE: 2-6 heures pour 50-100 epochs
- Diffusion: 12-48 heures pour 200 epochs

**Q: Erreur "out of memory" ?**
```bash
# Réduire le batch size
--batch_size 16

# Ou réduire la taille des images
--image_size 128
```

**Q: Puis-je arrêter et reprendre l'entraînement ?**
```bash
uv run python train.py --resume ./checkpoints/mon_modele/latest.pt
```
