
import cv2
import pandas as pd
import time

from pathlib import Path

from modules.restoration import (
    motion_kernel,
    wiener_deconvolution
)

from modules.evaluation import (
    calculate_mse,
    calculate_psnr,
    calculate_ssim
)


BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


def load_image(path):

    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(path)

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


reference = load_image(
    BASE_DIR / "dataset/sharp/image_00001.png"
)

blurred = load_image(
    BASE_DIR / "dataset/motion_blur/image_00001.png"
)


# Parameter combinations

kernel_sizes = [7, 11, 15, 21, 25]

angles = list(range(0, 180, 15))

balances = [0.001, 0.005, 0.01, 0.03, 0.05]

results = []

baseline_psnr = calculate_psnr(
    reference,
    blurred
)

baseline_ssim = calculate_ssim(
    reference,
    blurred
)

best_psnr = baseline_psnr

best_image = blurred.copy()

best_parameters = None

total = (
    len(kernel_sizes)
    * len(angles)
    * len(balances)
)

count = 0

start = time.perf_counter()

print("=" * 60)
print("RESTORATION PARAMETER OPTIMIZATION")
print("=" * 60)

print(f"Total combinations: {total}")

print(f"Baseline PSNR: {baseline_psnr:.4f}")

print(f"Baseline SSIM: {baseline_ssim:.4f}")


for size in kernel_sizes:

    for angle in angles:

        kernel = motion_kernel(
            size,
            angle
        )

        for balance in balances:

            restored = wiener_deconvolution(
                blurred,
                kernel,
                balance
            )

            mse = calculate_mse(
                reference,
                restored
            )

            psnr = calculate_psnr(
                reference,
                restored
            )

            ssim = calculate_ssim(
                reference,
                restored
            )

            results.append({
                "Kernel Size": size,
                "Angle": angle,
                "Balance": balance,
                "MSE": mse,
                "PSNR": psnr,
                "SSIM": ssim
            })

            count += 1

            if psnr > best_psnr:

                best_psnr = psnr

                best_image = restored.copy()

                best_parameters = {
                    "Kernel Size": size,
                    "Angle": angle,
                    "Balance": balance,
                    "MSE": mse,
                    "PSNR": psnr,
                    "SSIM": ssim
                }

                print(
                    f"\nNew best result: "
                    f"PSNR={psnr:.4f}, "
                    f"SSIM={ssim:.4f}, "
                    f"Size={size}, "
                    f"Angle={angle}, "
                    f"Balance={balance}"
                )

            if count % 25 == 0:

                print(
                    f"Progress: {count}/{total}"
                )


# Save all experiment results

df = pd.DataFrame(results)

df = df.sort_values(
    by="PSNR",
    ascending=False
)

df.to_csv(
    OUTPUT_DIR / "restoration_experiments.csv",
    index=False
)


# Save best restored image

cv2.imwrite(
    str(OUTPUT_DIR / "optimized_restoration.png"),
    cv2.cvtColor(
        best_image,
        cv2.COLOR_RGB2BGR
    )
)


elapsed = time.perf_counter() - start


print("\n" + "=" * 60)

print("OPTIMIZATION COMPLETED")

print("=" * 60)

print(f"Original PSNR: {baseline_psnr:.4f}")

print(f"Best PSNR: {best_psnr:.4f}")

print(
    f"PSNR Improvement: "
    f"{best_psnr - baseline_psnr:.4f} dB"
)

if best_parameters is not None:

    print("\nBest Parameters:")

    for key, value in best_parameters.items():

        print(f"{key}: {value}")

else:

    print(
        "No tested restoration improved PSNR. "
        "Blurred input retained."
    )

print(f"\nExecution Time: {elapsed:.2f} seconds")

print("\nTop 10 Results:")

print(df.head(10).to_string(index=False))

print("\nOutput files:")

print("outputs/optimized_restoration.png")

print("outputs/restoration_experiments.csv")
