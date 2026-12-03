import os
import cv2
import matplotlib.pyplot as plt
import numpy as np

from image_loader import load_image
from noise import add_gaussian_noise, add_salt_pepper_noise
from filters import (
    apply_mean_filter,
    apply_gaussian_filter,
    apply_median_filter
)

image = load_image("data/original/test_image.jpg")

rng = np.random.default_rng(42)

noisy_gaussian = add_gaussian_noise(image, rng=rng)
noisy_sp = add_salt_pepper_noise(image, rng=rng)

filters = {
    "Mean": apply_mean_filter,
    "Gaussian": apply_gaussian_filter,
    "Median": apply_median_filter
}

output_dir = "outputs/visual_results"
os.makedirs(output_dir, exist_ok=True)

images = {
    "01_original": image,
    "02_gaussian_noisy": noisy_gaussian,
    "03_salt_pepper_noisy": noisy_sp,
}

for name, function in filters.items():
    images[f"gaussian_{name.lower()}"] = function(noisy_gaussian, 5)
    images[f"salt_pepper_{name.lower()}"] = function(noisy_sp, 5)

for name, img in images.items():
    cv2.imwrite(os.path.join(output_dir, f"{name}.png"), img)

print(f"Generated {len(images)} images in {output_dir}")
