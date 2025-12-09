# Comment Télécharger CelebA Manuellement

Le dataset CelebA ne peut souvent pas être téléchargé automatiquement depuis Google Drive (quotas dépassés). Voici comment le télécharger manuellement.

## Option 1: Kaggle (Recommandé - Plus Simple)

### 1. Installer Kaggle CLI
```bash
uv add kaggle
```

### 2. Configurer les credentials
- Allez sur https://www.kaggle.com/account
- Cliquez sur "Create New API Token"
- Placez le fichier `kaggle.json` dans `~/.kaggle/`

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 3. Télécharger CelebA
```bash
cd datasets
kaggle datasets download -d jessicali9530/celeba-dataset
unzip celeba-dataset.zip
```

### 4. Organiser les fichiers
Le script d'entraînement s'attend à cette structure:
```
datasets/celeba/
└── img_align_celeba/
    ├── 000001.jpg
    ├── 000002.jpg
    └── ...
```

Réorganisez si nécessaire:
```bash
mkdir -p celeba
mv img_align_celeba celeba/
```

## Option 2: Téléchargement Direct

### 1. Télécharger depuis le site officiel
- Site: http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
- Ou Google Drive: https://drive.google.com/drive/folders/0B7EVK8r0v71pWEZsZE9oNnFzTm8

### 2. Télécharger `img_align_celeba.zip`
C'est le fichier principal (~1.4 GB) contenant toutes les images.

### 3. Extraire dans le bon dossier
```bash
cd datasets
mkdir -p celeba
cd celeba
# Placez img_align_celeba.zip ici
unzip img_align_celeba.zip
```

## Option 3: Utiliser gdown directement

Si Google Drive fonctionne (pas toujours le cas):

```bash
# Installer gdown (déjà installé)
cd datasets
mkdir -p celeba

# Télécharger (peut échouer si quota dépassé)
gdown --id 0B7EVK8r0v71pZjFTYXZWM3FlRnM -O celeba/img_align_celeba.zip
cd celeba
unzip img_align_celeba.zip
```

## Vérifier l'installation

Après téléchargement, vérifiez la structure:

```bash
ls -la datasets/celeba/img_align_celeba/ | head -20
```

Vous devriez voir:
```
000001.jpg
000002.jpg
000003.jpg
...
202599.jpg  (total: 202,599 images)
```

## Utiliser CelebA dans l'entraînement

Une fois téléchargé manuellement, lancez:

```bash
uv run python train.py --config vae_celeba_256
```

Le script détectera automatiquement que le dataset est déjà présent.

## Alternative: Utilisez CIFAR-10 (Plus Simple)

Si CelebA pose problème, **CIFAR-10 fonctionne parfaitement** et se télécharge automatiquement:

```bash
# Entraînement VAE sur CIFAR-10
uv run python train.py --config vae_cifar10_256

# Diffusion sur CIFAR-10
uv run python train.py --config diffusion_cifar10_256
```

CIFAR-10 contient 50,000 images d'objets variés et est excellent pour apprendre et tester.

## Autres Datasets Disponibles

### ImageNet (Si vous l'avez déjà)
```bash
# Votre structure ImageNet doit être:
# datasets/imagenet/train/class_name/images.jpg

uv run python train.py \
  --model vae \
  --dataset ./datasets/imagenet \
  --image_size 256 \
  --epochs 100
```

### Vos propres images
```bash
# Mettez vos images dans datasets/my_images/
uv run python train.py \
  --model vae \
  --dataset ./datasets/my_images \
  --image_size 256 \
  --epochs 100
```

## Problèmes Courants

### "Quota exceeded" sur Google Drive
- Attendez 24h et réessayez
- Utilisez Kaggle (Option 1)
- Téléchargez manuellement (Option 2)

### Structure de dossier incorrecte
Le script attend exactement:
```
datasets/celeba/img_align_celeba/*.jpg
```

Pas:
```
datasets/celeba/*.jpg  ❌
datasets/img_align_celeba/*.jpg  ❌
```

### Fichiers corrompus
```bash
# Vérifier l'intégrité
cd datasets/celeba/img_align_celeba
file *.jpg | grep -v "JPEG image data" | head
```

Si des fichiers sont corrompus, re-téléchargez.
