
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load average experimental results
df = pd.read_csv("outputs/metrics/average_results.csv")

os.makedirs("outputs/figures", exist_ok=True)

filters = ["Mean", "Gaussian", "Median"]
noise_types = ["Gaussian", "Salt-and-Pepper"]

x = np.arange(len(filters))
width = 0.35


def create_comparison_chart(
    mean_column,
    std_column,
    ylabel,
    title,
    filename
):
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, noise in enumerate(noise_types):

        subset = (
            df[df["Noise Type"] == noise]
            .set_index("Filter")
            .loc[filters]
        )

        means = subset[mean_column]
        errors = subset[std_column]

        positions = x + (i - 0.5) * width

        ax.bar(
            positions,
            means,
            width,
            yerr=errors,
            capsize=5,
            label=noise
        )

    ax.set_xticks(x)
    ax.set_xticklabels(filters)
    ax.set_xlabel("Denoising Filter")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        f"outputs/figures/{filename}",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# MSE comparison
create_comparison_chart(
    "MSE_Mean",
    "MSE_Std",
    "Mean Squared Error (MSE)",
    "Average MSE Comparison with Standard Deviation",
    "mse_average_errorbars.png"
)

# PSNR comparison
create_comparison_chart(
    "PSNR_Mean",
    "PSNR_Std",
    "Peak Signal-to-Noise Ratio (dB)",
    "Average PSNR Comparison with Standard Deviation",
    "psnr_average_errorbars.png"
)

print("Average comparison charts saved successfully!")
