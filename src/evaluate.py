
import os
import pandas as pd

from image_loader import load_image
from noise import add_gaussian_noise, add_salt_pepper_noise
from filters import (
    apply_mean_filter,
    apply_gaussian_filter,
    apply_median_filter
)
from metrics import calculate_mse, calculate_psnr


# Load original image
image = load_image("data/original/test_image.jpg")

# Generate noisy images
gaussian_noisy = add_gaussian_noise(image)
salt_pepper_noisy = add_salt_pepper_noise(image)


# Define filters
filters = {
    "Mean": apply_mean_filter,
    "Gaussian": apply_gaussian_filter,
    "Median": apply_median_filter
}


results = []

# Evaluate Gaussian noise
for filter_name, filter_function in filters.items():

    restored = filter_function(gaussian_noisy)

    mse = calculate_mse(image, restored)
    psnr = calculate_psnr(image, restored)

    results.append({
        "Noise Type": "Gaussian",
        "Filter": filter_name,
        "MSE": mse,
        "PSNR (dB)": psnr
    })


# Evaluate salt-and-pepper noise
for filter_name, filter_function in filters.items():

    restored = filter_function(salt_pepper_noisy)

    mse = calculate_mse(image, restored)
    psnr = calculate_psnr(image, restored)

    results.append({
        "Noise Type": "Salt-and-Pepper",
        "Filter": filter_name,
        "MSE": mse,
        "PSNR (dB)": psnr
    })


# Create results table
results_df = pd.DataFrame(results)

print("\nDENOISING PERFORMANCE RESULTS")
print("=" * 65)
print(results_df.to_string(index=False))

# Save results
os.makedirs("outputs/metrics", exist_ok=True)

results_df.to_csv(
    "outputs/metrics/denoising_results.csv",
    index=False
)

print("\nResults saved to outputs/metrics/denoising_results.csv")
