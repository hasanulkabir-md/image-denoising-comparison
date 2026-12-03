
import numpy as np


def add_gaussian_noise(image, mean=0, sigma=25, rng=None):
    """Add Gaussian noise to a grayscale image."""

    if rng is None:
        rng = np.random.default_rng()

    image_float = image.astype(np.float32)

    noise = rng.normal(mean, sigma, image.shape)

    noisy_image = image_float + noise
    noisy_image = np.clip(noisy_image, 0, 255)

    return noisy_image.astype(np.uint8)


def add_salt_pepper_noise(image, amount=0.05, rng=None):
    """Add salt-and-pepper noise to unique pixel positions."""

    if rng is None:
        rng = np.random.default_rng()

    noisy_image = image.copy()

    total_pixels = image.size
    num_pixels = int(amount * total_pixels)

    selected_indices = rng.choice(
        total_pixels,
        num_pixels,
        replace=False
    )

    num_salt = num_pixels // 2

    flat_image = noisy_image.ravel()

    flat_image[selected_indices[:num_salt]] = 255
    flat_image[selected_indices[num_salt:]] = 0

    return noisy_image
