
import matplotlib.pyplot as plt

from image_loader import load_image
from noise import add_gaussian_noise, add_salt_pepper_noise


# Load original grayscale image
image = load_image("data/original/test_image.jpg")

# Generate noisy images
gaussian_noisy = add_gaussian_noise(image)
salt_pepper_noisy = add_salt_pepper_noise(image)

# Display all three images
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(gaussian_noisy, cmap="gray")
plt.title("Gaussian Noise")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(salt_pepper_noisy, cmap="gray")
plt.title("Salt-and-Pepper Noise")
plt.axis("off")

plt.tight_layout()
plt.show()
