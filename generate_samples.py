"""
Script to generate samples from a trained model
"""

import argparse
from pathlib import Path
from generator import CustomImageGenerator


def main():
    parser = argparse.ArgumentParser(description="Generate images from trained model")
    parser.add_argument('checkpoint', type=str,
                        help='Path to checkpoint file or directory')
    parser.add_argument('--num_images', type=int, default=16,
                        help='Number of images to generate')
    parser.add_argument('--output', type=str, default='./generated_samples',
                        help='Output directory for generated images')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--model_type', type=str, choices=['vae', 'diffusion'],
                        help='Model type (auto-detected if not specified)')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("Image Generation")
    print(f"{'='*60}\n")

    # Initialize generator
    generator = CustomImageGenerator(
        checkpoint_path=args.checkpoint,
        model_type=args.model_type
    )

    # Generate images
    images = generator.generate(
        num_images=args.num_images,
        seed=args.seed
    )

    # Save individual images
    print(f"\nSaving {len(images)} images to {output_dir}...")
    for i, img in enumerate(images):
        output_path = output_dir / f"sample_{i:04d}.png"
        img.save(output_path)

    print(f"✅ Images saved to {output_dir}")

    # Create grid
    try:
        import torch
        import torchvision.utils as vutils
        from PIL import Image
        import numpy as np

        print("\nCreating image grid...")

        # Convert back to tensors
        tensors = []
        for img in images:
            img_array = np.array(img) / 255.0
            tensor = torch.from_numpy(img_array).permute(2, 0, 1).float()
            tensors.append(tensor)

        grid_tensor = torch.stack(tensors)
        grid = vutils.make_grid(grid_tensor, nrow=int(len(images)**0.5), padding=2)

        # Save grid
        grid_np = grid.permute(1, 2, 0).numpy()
        grid_img = Image.fromarray((grid_np * 255).astype('uint8'))
        grid_path = output_dir / "grid.png"
        grid_img.save(grid_path)

        print(f"✅ Grid saved to {grid_path}")

    except Exception as e:
        print(f"Could not create grid: {e}")

    print(f"\n{'='*60}")
    print("Generation Complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
