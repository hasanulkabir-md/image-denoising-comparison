
import cv2
import matplotlib.pyplot as plt


def load_image(image_path):
    """Load an image in grayscale format."""

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    return image


def display_image(image, title="Original Grayscale Image"):
    """Display the grayscale image."""

    plt.figure(figsize=(6, 6))
    plt.imshow(image, cmap="gray", vmin=0, vmax=255)
    plt.title(title)
    plt.axis("off")
    plt.show()


if __name__ == "__main__":

    image_path = "data/original/test_image.jpg"

    image = load_image(image_path)

    print("Image loaded successfully!")
    print("Image dimensions:", image.shape)
    print("Data type:", image.dtype)
    print("Minimum pixel value:", image.min())
    print("Maximum pixel value:", image.max())

    display_image(image)
