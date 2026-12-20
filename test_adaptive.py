
import cv2
import pandas as pd

from pathlib import Path
from pprint import pprint

from modules.restoration import automatic_restore

from modules.evaluation import evaluate_restoration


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


print("=" * 60)

print("ADAPTIVE AI IMAGE RESTORATION")

print("=" * 60)


# The restoration algorithm receives
# only the blurred image.

result = automatic_restore(
    blurred,
    adaptive=True
)

restored = result["image"]


print("\nRESTORATION RESULTS\n")

pprint({
    key: value
    for key, value in result.items()
    if key not in ["image", "candidates"]
})


# The sharp reference is used only
# after restoration for evaluation.

metrics = evaluate_restoration(
    reference,
    blurred,
    restored
)


print("\nIMAGE QUALITY EVALUATION\n")

pprint(metrics)


comparison = pd.DataFrame({

    "Metric": [
        "MSE",
        "PSNR",
        "SSIM"
    ],

    "Before": [
        metrics["before"]["MSE"],
        metrics["before"]["PSNR"],
        metrics["before"]["SSIM"]
    ],

    "After": [
        metrics["after"]["MSE"],
        metrics["after"]["PSNR"],
        metrics["after"]["SSIM"]
    ]

})


print("\nQUALITY COMPARISON\n")

print(
    comparison.to_string(index=False)
)


if result["candidates"]:

    candidates = pd.DataFrame(
        result["candidates"]
    )

    print("\nTOP RESTORATION CANDIDATES\n")

    print(
        candidates.to_string(index=False)
    )

    candidates.to_csv(
        OUTPUT_DIR / "adaptive_candidates.csv",
        index=False
    )


comparison.to_csv(
    OUTPUT_DIR / "adaptive_evaluation.csv",
    index=False
)


cv2.imwrite(
    str(
        OUTPUT_DIR / "adaptive_restoration.png"
    ),
    cv2.cvtColor(
        restored,
        cv2.COLOR_RGB2BGR
    )
)


print("\n" + "=" * 60)

print("ADAPTIVE RESTORATION COMPLETED")

print("=" * 60)

print(
    "Saved: outputs/adaptive_restoration.png"
)

print(
    "Saved: outputs/adaptive_evaluation.csv"
)
