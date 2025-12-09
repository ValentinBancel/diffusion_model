# 🎨 Photo Gen - Générateur d'Images IA

Application locale de génération d'images Text-to-Image optimisée pour **Apple Silicon (M2 Pro)** avec accélération **MPS** (Metal Performance Shaders).

## ✨ Fonctionnalités

- 🚀 Génération d'images via Stable Diffusion 2.1
- ⚡ Optimisé pour Apple Silicon (M2/M3) avec MPS
- 🎛️ Interface web intuitive avec Gradio
- 💾 Gestion mémoire optimisée (attention slicing)
- 🎯 Contrôle précis : steps, guidance, résolution, seed

## 🔧 Prérequis

- macOS avec puce Apple Silicon (M1/M2/M3)
- Python 3.10+
- `uv` installé ([Installation](https://docs.astral.sh/uv/))

## 📦 Installation

### 1. Cloner/Créer le projet

```bash
cd /Users/valentin/Documents/photo_gen
```

### 2. Installer les dépendances avec uv

```bash
# Ajouter les dépendances essentielles
uv add torch torchvision torchaudio
uv add diffusers transformers accelerate
uv add gradio
uv add pillow safetensors
```

### 3. Synchroniser l'environnement

```bash
uv sync
```

## 🚀 Utilisation

### Lancer l'application

```bash
uv run python app.py
```

L'interface s'ouvrira automatiquement dans votre navigateur à `http://127.0.0.1:7860`

> ⏳ **Note :** Le premier démarrage téléchargera le modèle (~5 GB) et peut prendre quelques minutes.

### Interface Gradio

1. **Entrez votre prompt** : Décrivez l'image souhaitée
2. **(Optionnel) Negative prompt** : Éléments à éviter
3. **Ajustez les paramètres** si nécessaire
4. **Cliquez sur "Générer"**

## ⚙️ Optimisations Apple Silicon

### Activées automatiquement

- ✅ **MPS Device** : `pipe.to("mps")`
- ✅ **Float16** : Réduit l'empreinte mémoire de 50%
- ✅ **Attention Slicing** : `enable_attention_slicing()` - Critique pour éviter OOM
- ✅ **DPM Scheduler** : Génération 2x plus rapide
- ✅ **Cache Clearing** : Nettoyage automatique de la mémoire MPS

### Code clé dans `generator.py`

```python
# Chargement optimisé
self.pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    use_safetensors=True
)

# Déplacement vers MPS
self.pipe = self.pipe.to("mps")

# Attention slicing (ESSENTIEL pour M2)
self.pipe.enable_attention_slicing()
```

## 📊 Performances sur M2 Pro

| Résolution | Steps | Temps moyen |
|------------|-------|-------------|
| 512x512    | 25    | ~20-30s     |
| 768x768    | 30    | ~40-50s     |
| 512x768    | 25    | ~25-35s     |

## 🎯 Exemples de Prompts

### Bon prompt
```
A majestic lion in a mystical forest, golden hour lighting,
photorealistic, highly detailed, 8k, professional photography
```

### Avec negative prompt
```
Prompt: Serene Japanese garden with cherry blossoms
Negative: people, buildings, modern, low quality, blurry
```

## 🛠️ Architecture du Code

```
photo_gen/
├── app.py              # Interface Gradio + logique UI
├── generator.py        # Classe ImageGenerator (modèle + optimisations)
├── pyproject.toml      # Configuration uv
└── README.md
```

### `generator.py`
Classe `ImageGenerator` qui gère :
- Chargement du modèle avec cache
- Optimisations MPS
- Génération d'images
- Gestion mémoire

### `app.py`
- Interface Gradio complète
- Gestion des événements
- Exemples prédéfinis

## 🔍 Dépannage

### Erreur "MPS backend out of memory"

**Solution :** Réduisez la résolution ou le nombre de steps
- Passez de 512x512 à 384x384
- Réduisez steps de 30 à 20

### Le modèle ne se charge pas

**Vérifiez :**
```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

Devrait retourner `True`

### Images de mauvaise qualité

- Augmentez `num_inference_steps` (30-40)
- Ajustez `guidance_scale` (7.5-10)
- Utilisez des prompts plus détaillés
- Ajoutez un negative prompt

## 📚 Ressources

- [Diffusers Documentation](https://huggingface.co/docs/diffusers)
- [Gradio Documentation](https://www.gradio.app/docs/)
- [uv Documentation](https://docs.astral.sh/uv/)
- [MPS Backend PyTorch](https://pytorch.org/docs/stable/notes/mps.html)

## 🎓 Paramètres Expliqués

- **num_inference_steps** : Plus élevé = meilleure qualité mais plus lent (20-50)
- **guidance_scale** : Force du prompt (7-12 recommandé)
- **width/height** : Doivent être multiples de 8 (512, 576, 640, 768...)
- **seed** : Pour reproductibilité (même seed = même image)

## 🔐 License & Crédits

- Stable Diffusion : [CreativeML Open RAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
- Code : MIT License
