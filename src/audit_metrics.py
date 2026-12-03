
import numpy as np

from metrics import calculate_mse, calculate_psnr

# Test 1: Identical images
original = np.array([[100, 150], [200, 250]], dtype=np.uint8)
identical = original.copy()

# Test 2: Constant difference of 10
processed = np.clip(
    original.astype(np.int16) + 10,
    0,
    255
).astype(np.uint8)

# Test 3: Completely different image
black = np.zeros((2, 2), dtype=np.uint8)
white = np.full((2, 2), 255, dtype=np.uint8)

print("METRICS AUDIT")
print("=" * 45)

print("\nTest 1: Identical images")
print("MSE:", calculate_mse(original, identical))
print("PSNR:", calculate_psnr(original, identical))

print("\nTest 2: Difference of 10")
print("MSE:", calculate_mse(original, processed))
print("PSNR:", calculate_psnr(original, processed))

print("\nTest 3: Black vs White")
print("MSE:", calculate_mse(black, white))
print("PSNR:", calculate_psnr(black, white))
 