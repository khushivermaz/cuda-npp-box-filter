#!/usr/bin/env python3
"""
generate_images.py
Generates 20 synthetic grayscale PNG test images for the box filter processor.
Images include random noise, gradients, and geometric shapes to make filtering
results visually meaningful.
"""

import os
import numpy as np
from PIL import Image, ImageDraw

OUTPUT_DIR = "input"
NUM_IMAGES = 20
WIDTH, HEIGHT = 512, 512

os.makedirs(OUTPUT_DIR, exist_ok=True)

rng = np.random.default_rng(42)

for i in range(NUM_IMAGES):
    # Alternate between different synthetic patterns
    pattern = i % 4

    if pattern == 0:
        # Random noise
        arr = rng.integers(0, 255, (HEIGHT, WIDTH), dtype=np.uint8)

    elif pattern == 1:
        # Horizontal gradient with noise
        gradient = np.linspace(0, 255, WIDTH, dtype=np.uint8)
        arr = np.tile(gradient, (HEIGHT, 1))
        noise = rng.integers(0, 30, (HEIGHT, WIDTH), dtype=np.uint8)
        arr = np.clip(arr.astype(np.int16) + noise - 15, 0, 255).astype(np.uint8)

    elif pattern == 2:
        # Radial gradient
        cx, cy = WIDTH // 2, HEIGHT // 2
        Y, X = np.ogrid[:HEIGHT, :WIDTH]
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
        arr = np.clip(255 - dist * 255 / dist.max(), 0, 255).astype(np.uint8)

    else:
        # Geometric shapes on dark background
        arr = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        img_pil = Image.fromarray(arr)
        draw = ImageDraw.Draw(img_pil)
        for _ in range(10):
            x0 = int(rng.integers(0, WIDTH - 50))
            y0 = int(rng.integers(0, HEIGHT - 50))
            x1 = x0 + int(rng.integers(20, 100))
            y1 = y0 + int(rng.integers(20, 100))
            fill = int(rng.integers(100, 255))
            draw.rectangle([x0, y0, x1, y1], fill=fill)
        arr = np.array(img_pil)

    out_path = os.path.join(OUTPUT_DIR, f"img_{i:03d}.png")
    Image.fromarray(arr).save(out_path)
    print(f"Generated: {out_path}")

print(f"\nDone. {NUM_IMAGES} images saved to '{OUTPUT_DIR}/'")
