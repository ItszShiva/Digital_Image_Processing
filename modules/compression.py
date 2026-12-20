
import cv2
import numpy as np

from skimage.metrics import structural_similarity


# ==========================================
# JPEG IMAGE COMPRESSION
# ==========================================

def compress_image(image, quality=75):

    quality = int(
        np.clip(quality, 1, 100)
    )

    if image.ndim == 3:

        input_image = cv2.cvtColor(
            image, cv2.COLOR_RGB2BGR
        )

    else:

        input_image = image

    parameters = [
        cv2.IMWRITE_JPEG_QUALITY,
        quality
    ]

    success, encoded = cv2.imencode(
        ".jpg",
        input_image,
        parameters
    )

    if not success:

        raise ValueError(
            "JPEG compression failed."
        )

    decode_mode = (
        cv2.IMREAD_COLOR
        if image.ndim == 3
        else cv2.IMREAD_GRAYSCALE
    )

    compressed = cv2.imdecode(
        encoded,
        decode_mode
    )

    if compressed is None:

        raise ValueError(
            "JPEG decoding failed."
        )

    if image.ndim == 3:

        compressed = cv2.cvtColor(
            compressed,
            cv2.COLOR_BGR2RGB
        )

    return compressed, encoded.tobytes()


# ==========================================
# COMPRESSION QUALITY METRICS
# ==========================================

def compression_metrics(
    original,
    compressed,
    original_size,
    compressed_size
):

    if original.shape != compressed.shape:

        raise ValueError(
            "Image dimensions must match."
        )

    original_float = original.astype(
        np.float64
    )

    compressed_float = compressed.astype(
        np.float64
    )

    mse = float(
        np.mean(
            (
                original_float
                - compressed_float
            ) ** 2
        )
    )

    if mse == 0:

        psnr = float("inf")

    else:

        psnr = float(
            10 * np.log10(
                (255.0 ** 2) / mse
            )
        )

    win_size = min(
        7, *original.shape[:2]
    )

    if win_size % 2 == 0:

        win_size -= 1

    if win_size < 3:

        raise ValueError(
            "Image is too small for SSIM."
        )

    ssim = structural_similarity(
        original,
        compressed,
        data_range=255,
        channel_axis=(
            -1 if original.ndim == 3
            else None
        ),
        win_size=win_size
    )

    ratio = (
        original_size / compressed_size
        if compressed_size > 0
        else 0
    )

    reduction = (
        (
            1 - compressed_size / original_size
        ) * 100
        if original_size > 0
        else 0
    )

    return {
        "mse": mse,
        "psnr": psnr,
        "ssim": float(ssim),
        "ratio": ratio,
        "reduction": reduction,
        "original_size": original_size,
        "compressed_size": compressed_size
    }
