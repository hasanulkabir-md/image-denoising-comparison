
import matplotlib.pyplot as plt

from image_loader import load_image
from noise import add_gaussian_noise, add_salt_pepper_noise
from filters import (
    apply_mean_filter,
    apply_gaussian_filter,
    apply_median_filter
)

# Load original image
image = load_image("data/original/test_image.jpg")

# Generate noisy images
gaussian_noisy = add_gaussian_noise(image)
salt_pepper_noisy = add_salt_pepper_noise(image)

# Apply filters to Gaussian noisy image
gaussian_mean = apply_mean_filter(gaussian_noisy)
gaussian_gaussian = apply_gaussian_filter(gaussian_noisy)
gaussian_median = apply_median_filter(gaussian_noisy)

# Apply filters to salt-and-pepper noisy image
sp_mean = apply_mean_filter(salt_pepper_noisy)
sp_gaussian = apply_gaussian_filter(salt_pepper_noisy)
sp_median = apply_median_filter(salt_pepper_noisy)

# Display comparison
fig, axes = plt.subplots(2, 4, figsize=(16, 8))

images = [
    (gaussian_noisy, "Gaussian Noise"),
    (gaussian_mean, "Mean Filter"),
    (gaussian_gaussian, "Gaussian Filter"),
    (gaussian_median, "Median Filter"),
    (salt_pepper_noisy, "Salt-and-Pepper Noise"),
    (sp_mean, "Mean Filter"),
    (sp_gaussian, "Gaussian Filter"),
    (sp_median, "Median Filter")
]

for ax, (img, title) in zip(axes.flat, images):
    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()
