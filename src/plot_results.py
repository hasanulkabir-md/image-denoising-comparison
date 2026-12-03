
import os
import pandas as pd
import matplotlib.pyplot as plt

# Load experimental results
df = pd.read_csv("outputs/metrics/denoising_results.csv")

# Create output directory
os.makedirs("outputs/figures", exist_ok=True)

# Consistent filter order
filter_order = ["Mean", "Gaussian", "Median"]
noise_types = ["Gaussian", "Salt-and-Pepper"]

# Plot MSE
fig, ax = plt.subplots(figsize=(9, 5))

for i, noise in enumerate(noise_types):
    subset = df[df["Noise Type"] == noise].set_index("Filter")
    values = subset.loc[filter_order, "MSE"]

    positions = [
        j + (i - 0.5) * 0.35
        for j in range(len(filter_order))
    ]

    ax.bar(positions, values, width=0.35, label=noise)

ax.set_xticks(range(len(filter_order)))
ax.set_xticklabels(filter_order)
ax.set_ylabel("Mean Squared Error (MSE)")
ax.set_xlabel("Denoising Filter")
ax.set_title("MSE Comparison of Denoising Filters")
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    "outputs/figures/mse_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# Plot PSNR
fig, ax = plt.subplots(figsize=(9, 5))

for i, noise in enumerate(noise_types):
    subset = df[df["Noise Type"] == noise].set_index("Filter")
    values = subset.loc[filter_order, "PSNR (dB)"]

    positions = [
        j + (i - 0.5) * 0.35
        for j in range(len(filter_order))
    ]

    ax.bar(positions, values, width=0.35, label=noise)

ax.set_xticks(range(len(filter_order)))
ax.set_xticklabels(filter_order)
ax.set_ylabel("Peak Signal-to-Noise Ratio (dB)")
ax.set_xlabel("Denoising Filter")
ax.set_title("PSNR Comparison of Denoising Filters")
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    "outputs/figures/psnr_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

print("Both comparison charts saved successfully!")
