"""
Dataset loaders for various image datasets
Supports CelebA, CIFAR-10, ImageNet subsets, and custom datasets
"""

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from pathlib import Path
from PIL import Image
from typing import Optional, Tuple
import os


class CustomImageDataset(Dataset):
    """
    Custom dataset for loading images from a directory
    """
    def __init__(self, root_dir: str, transform=None, extensions=('.jpg', '.jpeg', '.png', '.bmp')):
        """
        Args:
            root_dir: Directory containing images
            transform: Optional transforms to apply
            extensions: Tuple of valid file extensions
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.extensions = extensions

        # Find all image files
        self.image_paths = []
        for ext in extensions:
            self.image_paths.extend(list(self.root_dir.rglob(f'*{ext}')))

        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {root_dir} with extensions {extensions}")

        print(f"Found {len(self.image_paths)} images in {root_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img_path = self.image_paths[idx]

        # Load image
        image = Image.open(img_path).convert('RGB')

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        return image


def get_transforms(image_size: int = 256, normalize: bool = True) -> transforms.Compose:
    """
    Get standard image transforms

    Args:
        image_size: Target size for images
        normalize: Whether to normalize to [-1, 1]

    Returns:
        Composed transforms
    """
    transform_list = [
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor()
    ]

    if normalize:
        # Normalize to [-1, 1] for better training
        transform_list.append(transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]))

    return transforms.Compose(transform_list)


def create_celeba_dataloader(
    root: str = "./datasets",
    image_size: int = 256,
    batch_size: int = 32,
    num_workers: int = 4,
    download: bool = True
) -> DataLoader:
    """
    Create dataloader for CelebA dataset

    Args:
        root: Root directory for dataset
        image_size: Size to resize images
        batch_size: Batch size
        num_workers: Number of workers for data loading
        download: Whether to download dataset if not present

    Returns:
        DataLoader instance

    Note:
        First download may take a while (~1.4GB)
    """
    print(f"Loading CelebA dataset from {root}")

    transform = get_transforms(image_size)

    try:
        dataset = datasets.CelebA(
            root=root,
            split='train',
            transform=transform,
            download=download
        )

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True
        )

        print(f"CelebA dataset loaded: {len(dataset)} images")
        return dataloader

    except Exception as e:
        print(f"Error loading CelebA: {e}")
        print("You may need to manually download from: http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html")
        raise


def create_cifar10_dataloader(
    root: str = "./datasets",
    image_size: int = 256,
    batch_size: int = 32,
    num_workers: int = 4,
    download: bool = True
) -> DataLoader:
    """
    Create dataloader for CIFAR-10 dataset

    Args:
        root: Root directory for dataset
        image_size: Size to resize images (CIFAR-10 is originally 32x32)
        batch_size: Batch size
        num_workers: Number of workers
        download: Whether to download if not present

    Returns:
        DataLoader instance
    """
    print(f"Loading CIFAR-10 dataset from {root}")

    transform = get_transforms(image_size)

    dataset = datasets.CIFAR10(
        root=root,
        train=True,
        transform=transform,
        download=download
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    print(f"CIFAR-10 dataset loaded: {len(dataset)} images")
    return dataloader


def create_imagenet_dataloader(
    root: str = "./datasets/imagenet",
    image_size: int = 256,
    batch_size: int = 32,
    num_workers: int = 4
) -> DataLoader:
    """
    Create dataloader for ImageNet dataset

    Args:
        root: Root directory containing 'train' folder
        image_size: Size to resize images
        batch_size: Batch size
        num_workers: Number of workers

    Returns:
        DataLoader instance

    Note:
        Expects ImageNet to be pre-downloaded in standard format:
        root/train/class_folders/images.jpg
    """
    print(f"Loading ImageNet dataset from {root}")

    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    dataset = datasets.ImageFolder(
        root=os.path.join(root, 'train'),
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    print(f"ImageNet dataset loaded: {len(dataset)} images")
    return dataloader


def create_custom_dataloader(
    root: str,
    image_size: int = 256,
    batch_size: int = 32,
    num_workers: int = 4
) -> DataLoader:
    """
    Create dataloader for custom image directory

    Args:
        root: Directory containing images (will search recursively)
        image_size: Size to resize images
        batch_size: Batch size
        num_workers: Number of workers

    Returns:
        DataLoader instance

    Note:
        Place your images in the specified directory. Structure can be:
        - Flat: root/image1.jpg, root/image2.jpg, ...
        - Nested: root/subfolder1/image1.jpg, root/subfolder2/image2.jpg, ...
    """
    print(f"Loading custom dataset from {root}")

    transform = get_transforms(image_size)

    dataset = CustomImageDataset(
        root_dir=root,
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    return dataloader


def get_dataloader(
    dataset_name: str,
    root: str = "./datasets",
    image_size: int = 256,
    batch_size: int = 32,
    num_workers: int = 4,
    download: bool = True
) -> Tuple[DataLoader, int]:
    """
    Universal function to get any supported dataloader

    Args:
        dataset_name: Name of dataset ('celeba', 'cifar10', 'imagenet', or path to custom)
        root: Root directory for datasets
        image_size: Image size
        batch_size: Batch size
        num_workers: Number of workers
        download: Whether to download if available

    Returns:
        dataloader: DataLoader instance
        num_samples: Total number of samples

    Example:
        loader, n = get_dataloader('celeba', batch_size=64, image_size=256)
        loader, n = get_dataloader('./my_images', image_size=128)
    """
    dataset_name = dataset_name.lower()

    if dataset_name == 'celeba':
        dataloader = create_celeba_dataloader(root, image_size, batch_size, num_workers, download)
    elif dataset_name == 'cifar10':
        dataloader = create_cifar10_dataloader(root, image_size, batch_size, num_workers, download)
    elif dataset_name == 'imagenet':
        dataloader = create_imagenet_dataloader(root, image_size, batch_size, num_workers)
    else:
        # Assume it's a path to custom dataset
        if not os.path.exists(dataset_name):
            raise ValueError(f"Unknown dataset '{dataset_name}' and path does not exist")
        dataloader = create_custom_dataloader(dataset_name, image_size, batch_size, num_workers)

    num_samples = len(dataloader.dataset)

    return dataloader, num_samples


def preview_batch(dataloader: DataLoader, num_images: int = 8) -> None:
    """
    Preview a batch of images from the dataloader

    Args:
        dataloader: DataLoader to preview
        num_images: Number of images to show
    """
    import matplotlib.pyplot as plt

    # Get one batch
    batch = next(iter(dataloader))

    if isinstance(batch, (list, tuple)):
        images = batch[0]  # In case dataset returns (images, labels)
    else:
        images = batch

    # Denormalize from [-1, 1] to [0, 1]
    images = (images + 1) / 2.0
    images = torch.clamp(images, 0, 1)

    # Plot
    fig, axes = plt.subplots(1, num_images, figsize=(16, 2))
    for i in range(min(num_images, len(images))):
        ax = axes[i] if num_images > 1 else axes
        img = images[i].permute(1, 2, 0).cpu().numpy()
        ax.imshow(img)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('dataset_preview.png')
    print("Saved preview to dataset_preview.png")
    plt.close()
