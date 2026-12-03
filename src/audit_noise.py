
import numpy as np

from image_loader import load_image
from noise import add_gaussian_noise, add_salt_pepper_noise

image = load_image("data/original/test_image.jpg")

# Test Gaussian noise
np.random.seed(42)
gaussian = add_gaussian_noise(image)

# Test salt-and-pepper noise
np.random.seed(42)
salt_pepper = add_salt_pepper_noise(image)

# Count black and white pixels
salt_count = np.count_nonzero(salt_pepper == 255)
pepper_count = np.count_nonzero(salt_pepper == 0)

total_pixels = image.size
corrupted_pixels = salt_count + pepper_count

print("NOISE GENERATION AUDIT")
print("=" * 40)

print("Original image:", image.shape)
print("Total pixels:", total_pixels)

print("\nSalt-and-Pepper Results")
print("Salt pixels:", salt_count)
print("Pepper pixels:", pepper_count)
print("Total corrupted pixels:", corrupted_pixels)

print(
    "Actual corruption rate:",
    round(corrupted_pixels / total_pixels * 100, 4),
    "%"
)

print("\nGaussian Noise")
print("Minimum intensity:", gaussian.min())
print("Maximum intensity:", gaussian.max())
print("Data type:", gaussian.dtype)
