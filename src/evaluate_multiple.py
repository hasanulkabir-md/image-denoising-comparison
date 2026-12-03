
import os
import numpy as np
import pandas as pd

from image_loader import load_image
from noise import add_gaussian_noise, add_salt_pepper_noise
from filters import (
    apply_mean_filter,
    apply_gaussian_filter,
    apply_median_filter
)
from metrics import calculate_mse, calculate_psnr


# Experiment configuration
NUM_TRIALS = 10
KERNEL_SIZE = 5

# Load original image
image = load_image("data/original/test_image.jpg")

# Define filters
filters = {
    "Mean": lambda img: apply_mean_filter(img, KERNEL_SIZE),
    "Gaussian": lambda img: apply_gaussian_filter(img, KERNEL_SIZE),
    "Median": lambda img: apply_median_filter(img, KERNEL_SIZE)
}

# Store individual trial results
all_results = []

# Run independent trials
for trial in range(NUM_TRIALS):

    # Different reproducible noise samples
    rng = np.random.default_rng(42 + trial)

    noisy_images = {
        "Gaussian": add_gaussian_noise(image, rng=rng),
        "Salt-and-Pepper": add_salt_pepper_noise(image, rng=rng)
   }
    for noise_type, noisy_image in noisy_images.items():

        for filter_name, filter_function in filters.items():

            restored = filter_function(noisy_image)

            mse = calculate_mse(image, restored)
            psnr = calculate_psnr(image, restored)

            all_results.append({
                "Trial": trial + 1,
                "Noise Type": noise_type,
                "Filter": filter_name,
                "MSE": mse,
                "PSNR (dB)": psnr
            })


# Create detailed results
trial_df = pd.DataFrame(all_results)

# Calculate mean and standard deviation
summary_df = (
    trial_df
    .groupby(["Noise Type", "Filter"])
    .agg(
        MSE_Mean=("MSE", "mean"),
        MSE_Std=("MSE", "std"),
        PSNR_Mean=("PSNR (dB)", "mean"),
        PSNR_Std=("PSNR (dB)", "std")
    )
    .reset_index()
)

# Display summary
print("\n10-TRIAL EXPERIMENT RESULTS")
print("=" * 90)
print(summary_df.round(4).to_string(index=False))

# Save both datasets
os.makedirs("outputs/metrics", exist_ok=True)

trial_df.to_csv(
    "outputs/metrics/all_trial_results.csv",
    index=False
)

summary_df.to_csv(
    "outputs/metrics/average_results.csv",
    index=False
)

print("\nDetailed results saved: all_trial_results.csv")
print("Average results saved: average_results.csv")
