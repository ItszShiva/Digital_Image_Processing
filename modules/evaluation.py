
import cv2
import numpy as np

from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)


# ==========================================
# VALIDATE IMAGE PAIR
# ==========================================

def validate_images(reference, processed):

    if reference is None or processed is None:

        raise ValueError(
            "Both images are required."
        )

    if reference.shape != processed.shape:

        raise ValueError(
            "Images must have identical dimensions "
            "and channels."
        )


# ==========================================
# MEAN SQUARED ERROR
# ==========================================

def calculate_mse(reference, processed):

    validate_images(reference, processed)

    return float(
        mean_squared_error(
            reference,
            processed
        )
    )


# ==========================================
# PEAK SIGNAL-TO-NOISE RATIO
# ==========================================

def calculate_psnr(reference, processed):

    validate_images(reference, processed)

    if np.array_equal(reference, processed):

        return float("inf")

    return float(
        peak_signal_noise_ratio(
            reference,
            processed,
            data_range=255
        )
    )


# ==========================================
# STRUCTURAL SIMILARITY INDEX
# ==========================================

def calculate_ssim(reference, processed):

    validate_images(reference, processed)

    min_dimension = min(
        reference.shape[:2]
    )

    window_size = min(
        7,
        min_dimension
    )

    if window_size % 2 == 0:
        window_size -= 1

    if window_size < 3:

        raise ValueError(
            "Image is too small for SSIM."
        )

    channel_axis = (
        -1 if reference.ndim == 3 else None
    )

    return float(
        structural_similarity(
            reference,
            processed,
            data_range=255,
            channel_axis=channel_axis,
            win_size=window_size
        )
    )


# ==========================================
# SHARPNESS
# ==========================================

def calculate_sharpness(image):

    if image.ndim == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

    else:

        gray = image

    return float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )


# ==========================================
# ENTROPY
# ==========================================

def calculate_entropy(image):

    if image.ndim == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

    else:

        gray = image

    histogram, _ = np.histogram(
        gray.ravel(),
        bins=256,
        range=(0, 256)
    )

    probabilities = (
        histogram / histogram.sum()
    )

    probabilities = probabilities[
        probabilities > 0
    ]

    entropy = -np.sum(
        probabilities
        * np.log2(probabilities)
    )

    return float(entropy)


# ==========================================
# EDGE DENSITY
# ==========================================

def calculate_edge_density(image):

    if image.ndim == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

    else:

        gray = image

    edges = cv2.Canny(
        gray,
        50,
        150
    )

    return float(
        np.count_nonzero(edges)
        / edges.size
    )


# ==========================================
# REFERENCE-FREE IMAGE ANALYSIS
# ==========================================

def evaluate_single_image(image):

    return {
        "Sharpness": calculate_sharpness(image),
        "Entropy": calculate_entropy(image),
        "Edge Density": calculate_edge_density(image)
    }


# ==========================================
# FULL REFERENCE QUALITY EVALUATION
# ==========================================

def evaluate_image_quality(
    reference,
    processed
):

    validate_images(
        reference,
        processed
    )

    return {
        "MSE": calculate_mse(
            reference, processed
        ),

        "PSNR": calculate_psnr(
            reference, processed
        ),

        "SSIM": calculate_ssim(
            reference, processed
        ),

        "Reference Sharpness": calculate_sharpness(
            reference
        ),

        "Processed Sharpness": calculate_sharpness(
            processed
        ),

        "Reference Entropy": calculate_entropy(
            reference
        ),

        "Processed Entropy": calculate_entropy(
            processed
        )
    }


# ==========================================
# RESTORATION PERFORMANCE EVALUATION
# ==========================================

def evaluate_restoration(
    reference,
    blurred,
    restored
):

    before = evaluate_image_quality(
        reference,
        blurred
    )

    after = evaluate_image_quality(
        reference,
        restored
    )

    mse_reduction = (
        before["MSE"] - after["MSE"]
    )

    ssim_improvement = (
        after["SSIM"] - before["SSIM"]
    )

    if np.isfinite(before["PSNR"]):

        psnr_improvement = (
            after["PSNR"] - before["PSNR"]
        )

    else:

        psnr_improvement = None

    return {
        "before": before,
        "after": after,
        "MSE Reduction": mse_reduction,
        "PSNR Improvement": psnr_improvement,
        "SSIM Improvement": ssim_improvement
    }
