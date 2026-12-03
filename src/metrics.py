
import numpy as np


def calculate_mse(original, processed):
    """Calculate Mean Squared Error."""

    original = original.astype(np.float64)
    processed = processed.astype(np.float64)

    mse = np.mean((original - processed) ** 2)

    return mse


def calculate_psnr(original, processed):
    """Calculate Peak Signal-to-Noise Ratio."""

    mse = calculate_mse(original, processed)

    if mse == 0:
        return float("inf")

    psnr = 10 * np.log10((255 ** 2) / mse)

    return psnr
