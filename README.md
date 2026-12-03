# Comparative Performance Analysis of Mean, Gaussian, and Median Filters for Digital Image Denoising

## Overview

This project compares mean, Gaussian, and median filters for removing Gaussian and salt-and-pepper noise from grayscale images.

Performance is evaluated using Mean Squared Error (MSE) and Peak Signal-to-Noise Ratio (PSNR).

## Requirements

- Python 3
- OpenCV
- NumPy
- Matplotlib
- Pandas

## Run the experiment

```bash
python src/evaluate_multiple.py
```

## Generate visual results

```bash
python src/generate_visual_results.py
python src/create_report_figures.py
```

## Results

The experiment uses ten trials. The Gaussian filter performs best against Gaussian noise, while the median filter performs best against salt-and-pepper noise. Results are saved in the outputs directory.
