
import cv2
import numpy as np
from pathlib import Path
import random


# ==========================================
# DATASET CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

ORIGINAL_DIR = DATASET_DIR / "original"
SHARP_DIR = DATASET_DIR / "sharp"
GAUSSIAN_DIR = DATASET_DIR / "gaussian_blur"
MOTION_DIR = DATASET_DIR / "motion_blur"

IMAGE_SIZE = (256, 256)

SUPPORTED_FORMATS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

random.seed(42)


# ==========================================
# CREATE DATASET FOLDERS
# ==========================================

def create_folders():

    for folder in [
        ORIGINAL_DIR,
        SHARP_DIR,
        GAUSSIAN_DIR,
        MOTION_DIR
    ]:

        folder.mkdir(
            parents=True,
            exist_ok=True
        )


# ==========================================
# GAUSSIAN BLUR
# ==========================================

def apply_gaussian_blur(image):

    kernel_size = random.choice(
        [5, 7, 9, 11, 15, 21]
    )

    sigma = random.uniform(1.5, 5.0)

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigma
    )


# ==========================================
# MOTION BLUR
# ==========================================

def apply_motion_blur(image):

    size = random.choice(
        [7, 11, 15, 21, 25]
    )

    angle = random.uniform(0, 180)

    kernel = np.zeros(
        (size, size),
        dtype=np.float32
    )

    kernel[size // 2, :] = 1

    center = (
        (size - 1) / 2,
        (size - 1) / 2
    )

    rotation = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    kernel = cv2.warpAffine(
        kernel,
        rotation,
        (size, size)
    )

    kernel /= kernel.sum()

    result = cv2.filter2D(
        image,
        -1,
        kernel
    )

    return result


# ==========================================
# SAVE IMAGE
# ==========================================

def save_image(path, image):

    success, encoded = cv2.imencode(
        ".png", image
    )

    if not success:
        raise RuntimeError(
            f"Unable to encode {path}"
        )

    encoded.tofile(str(path))


# ==========================================
# PREPARE DATASET
# ==========================================

def prepare_dataset():

    create_folders()

    files = sorted([
        file
        for file in ORIGINAL_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower()
        in SUPPORTED_FORMATS
    ])

    if not files:

        print("No original images found.")
        print(f"Add images to: {ORIGINAL_DIR}")
        return

    print("=" * 50)
    print("IMAGE DATASET PREPARATION")
    print("=" * 50)

    print(f"Original images found: {len(files)}")

    count = 0

    for file in files:

        try:

            image = cv2.imdecode(
                np.fromfile(
                    str(file),
                    dtype=np.uint8
                ),
                cv2.IMREAD_COLOR
            )

            if image is None:

                print(f"Skipped: {file.name}")
                continue

            image = cv2.resize(
                image,
                IMAGE_SIZE,
                interpolation=cv2.INTER_AREA
            )

            count += 1

            filename = f"image_{count:05d}.png"

            # Sharp image

            save_image(
                SHARP_DIR / filename,
                image
            )

            # Gaussian blurred image

            gaussian = apply_gaussian_blur(
                image
            )

            save_image(
                GAUSSIAN_DIR / filename,
                gaussian
            )

            # Motion blurred image

            motion = apply_motion_blur(
                image
            )

            save_image(
                MOTION_DIR / filename,
                motion
            )

            print(
                f"[{count}/{len(files)}] "
                f"Processed {file.name}"
            )

        except Exception as error:

            print(
                f"Error processing "
                f"{file.name}: {error}"
            )

            raise

    print("=" * 50)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 50)

    print(f"Sharp images         : {count}")
    print(f"Gaussian blur images : {count}")
    print(f"Motion blur images   : {count}")
    print(f"Total generated      : {count * 3}")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    prepare_dataset()
