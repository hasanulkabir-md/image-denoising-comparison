
import cv2


def apply_mean_filter(image, kernel_size=5):
    """Apply mean (averaging) filter."""
    return cv2.blur(image, (kernel_size, kernel_size))


def apply_gaussian_filter(image, kernel_size=5):
    """Apply Gaussian smoothing filter."""
    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigmaX=0
    )


def apply_median_filter(image, kernel_size=5):
    """Apply median filter."""
    return cv2.medianBlur(image, kernel_size)
