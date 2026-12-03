import os
import cv2
import matplotlib.pyplot as plt

folder = "outputs/visual_results"
os.makedirs(folder, exist_ok=True)

def create_figure(title, filenames, labels, output):
    fig = plt.figure(figsize=(12, 8))
    grid = fig.add_gridspec(2, 6, wspace=0.08, hspace=0.22)

    positions = [
        grid[0, 0:2],
        grid[0, 2:4],
        grid[0, 4:6],
        grid[1, 1:3],
        grid[1, 3:5]
    ]

    for filename, label, position in zip(
        filenames, labels, positions
    ):
        path = os.path.join(folder, filename)
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise FileNotFoundError(path)

        ax = fig.add_subplot(position)
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(label, fontsize=11)
        ax.axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.savefig(
        os.path.join(folder, output),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)
    print("Created:", output)


create_figure(
    "Gaussian Noise Removal",
    [
        "01_original.png",
        "02_gaussian_noisy.png",
        "gaussian_mean.png",
        "gaussian_gaussian.png",
        "gaussian_median.png"
    ],
    [
        "(a) Original",
        "(b) Gaussian noisy",
        "(c) Mean filter",
        "(d) Gaussian filter",
        "(e) Median filter"
    ],
    "figure1_gaussian_comparison.png"
)

create_figure(
    "Salt-and-Pepper Noise Removal",
    [
        "01_original.png",
        "03_salt_pepper_noisy.png",
        "salt_pepper_mean.png",
        "salt_pepper_gaussian.png",
        "salt_pepper_median.png"
    ],
    [
        "(a) Original",
        "(b) Salt-and-pepper noisy",
        "(c) Mean filter",
        "(d) Gaussian filter",
        "(e) Median filter"
    ],
    "figure2_salt_pepper_comparison.png"
)
