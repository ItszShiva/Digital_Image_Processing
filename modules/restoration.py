
import cv2
import numpy as np
import time

from skimage.restoration import richardson_lucy

from modules.classification import predict_blur


# ==========================================
# GRAYSCALE CONVERSION
# ==========================================

def to_gray(image):

    if image.ndim == 2:
        return image

    return cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )


# ==========================================
# GAUSSIAN KERNEL
# ==========================================

def gaussian_kernel(size=9, sigma=2.0):

    size = max(3, int(size))

    if size % 2 == 0:
        size += 1

    kernel_1d = cv2.getGaussianKernel(
        size, max(float(sigma), 0.1)
    )

    kernel = np.outer(
        kernel_1d, kernel_1d
    )

    kernel /= kernel.sum()

    return kernel.astype(np.float32)


# ==========================================
# MOTION KERNEL
# ==========================================

def motion_kernel(size=15, angle=0):

    size = max(3, int(size))

    if size % 2 == 0:
        size += 1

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
        center, angle, 1.0
    )

    kernel = cv2.warpAffine(
        kernel,
        rotation,
        (size, size)
    )

    kernel /= kernel.sum()

    return kernel


# ==========================================
# PSF TO OTF CONVERSION
# ==========================================

def psf_to_otf(kernel, shape):

    kh, kw = kernel.shape

    if kh > shape[0] or kw > shape[1]:

        raise ValueError(
            "Kernel is larger than the image."
        )

    padded = np.zeros(
        shape, dtype=np.float32
    )

    padded[:kh, :kw] = kernel

    padded = np.roll(
        padded, -(kh // 2), axis=0
    )

    padded = np.roll(
        padded, -(kw // 2), axis=1
    )

    return np.fft.fft2(padded)


# ==========================================
# WIENER DECONVOLUTION
# ==========================================

def wiener_deconvolution(
    image,
    kernel,
    balance=0.01
):

    balance = max(float(balance), 1e-8)

    image_float = (
        image.astype(np.float32) / 255.0
    )

    pad = max(kernel.shape)

    if image.ndim == 3:

        padded = np.pad(
            image_float,
            ((pad, pad), (pad, pad), (0, 0)),
            mode="reflect"
        )

    else:

        padded = np.pad(
            image_float,
            ((pad, pad), (pad, pad)),
            mode="reflect"
        )

    kernel_fft = psf_to_otf(
        kernel, padded.shape[:2]
    )

    wiener_filter = (
        np.conj(kernel_fft)
        /
        (
            np.abs(kernel_fft) ** 2
            + balance
        )
    )

    # Preserve the DC component
    # to reduce brightness changes

    wiener_filter[0, 0] = 1.0

    def restore_channel(channel):

        image_fft = np.fft.fft2(channel)

        restored = np.fft.ifft2(
            image_fft * wiener_filter
        ).real

        return restored

    if image.ndim == 3:

        result = np.stack(
            [
                restore_channel(padded[:, :, i])
                for i in range(padded.shape[2])
            ],
            axis=-1
        )

    else:

        result = restore_channel(padded)

    result = result[pad:-pad, pad:-pad]

    return np.clip(
        np.rint(result * 255),
        0,
        255
    ).astype(np.uint8)


# ==========================================
# RICHARDSON-LUCY RESTORATION
# ==========================================

def richardson_lucy_restore(
    image,
    kernel,
    iterations=15
):

    image_float = (
        image.astype(np.float32) / 255.0
    )

    pad = max(kernel.shape)

    def restore_channel(channel):

        padded = np.pad(
            channel,
            ((pad, pad), (pad, pad)),
            mode="reflect"
        )

        restored = richardson_lucy(
            padded,
            kernel,
            num_iter=max(1, int(iterations)),
            clip=False
        )

        return restored[pad:-pad, pad:-pad]

    if image.ndim == 3:

        result = np.stack(
            [
                restore_channel(
                    image_float[:, :, i]
                )
                for i in range(image.shape[2])
            ],
            axis=-1
        )

    else:

        result = restore_channel(image_float)

    return np.clip(
        np.rint(result * 255),
        0,
        255
    ).astype(np.uint8)


# ==========================================
# UNSHARP MASKING
# ==========================================

def unsharp_mask(image, strength=1.0):

    blurred = cv2.GaussianBlur(
        image, (0, 0), 2.0
    )

    return cv2.addWeighted(
        image,
        1.0 + strength,
        blurred,
        -strength,
        0
    )


# ==========================================
# SHARPNESS MEASUREMENT
# ==========================================

def calculate_sharpness(image):

    gray = to_gray(image)

    return float(
        cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()
    )


# ==========================================
# NOISE ESTIMATION
# ==========================================

def estimate_noise(image):

    gray = to_gray(image).astype(np.float32)

    smooth = cv2.medianBlur(
        gray, 3
    )

    residual = gray - smooth

    gx = cv2.Sobel(
        gray, cv2.CV_32F, 1, 0
    )

    gy = cv2.Sobel(
        gray, cv2.CV_32F, 0, 1
    )

    gradient = cv2.magnitude(gx, gy)

    threshold = np.percentile(
        gradient, 30
    )

    flat_pixels = residual[
        gradient <= threshold
    ]

    if flat_pixels.size == 0:
        return 0.0

    median = np.median(flat_pixels)

    mad = np.median(
        np.abs(flat_pixels - median)
    )

    return float(mad / 0.6745)


# ==========================================
# MOTION ANGLE ESTIMATION
# ==========================================

def estimate_motion_angle(image):

    gray = to_gray(image).astype(np.float32)

    gx = cv2.Sobel(
        gray, cv2.CV_32F, 1, 0
    )

    gy = cv2.Sobel(
        gray, cv2.CV_32F, 0, 1
    )

    angles = list(range(0, 180, 15))

    scores = []

    for angle in angles:

        radians = np.deg2rad(angle)

        directional_gradient = (
            gx * np.cos(radians)
            - gy * np.sin(radians)
        )

        energy = np.mean(
            directional_gradient ** 2
        )

        scores.append(float(energy))

    # Motion blur tends to suppress
    # gradients along its direction.
    # This is an approximate heuristic.

    best_index = int(np.argmin(scores))

    return float(angles[best_index])


# ==========================================
# GAUSSIAN PARAMETER ESTIMATION
# ==========================================

def estimate_gaussian_parameters(image):

    sharpness = calculate_sharpness(image)

    if sharpness < 50:

        size = 15
        sigma = 3.5

    elif sharpness < 150:

        size = 11
        sigma = 2.5

    else:

        size = 7
        sigma = 1.5

    return {
        "kernel_size": size,
        "sigma": sigma
    }


# ==========================================
# MOTION PARAMETER ESTIMATION
# ==========================================

def estimate_motion_parameters(image):

    angle = estimate_motion_angle(image)

    sharpness = calculate_sharpness(image)

    if sharpness < 50:

        size = 21

    elif sharpness < 150:

        size = 15

    else:

        size = 7

    return {
        "kernel_size": size,
        "angle": angle
    }


# ==========================================
# REFERENCE-FREE CANDIDATE ASSESSMENT
# ==========================================

def restoration_score(
    original,
    restored,
    kernel
):

    original_gray = to_gray(
        original
    ).astype(np.float32)

    restored_gray = to_gray(
        restored
    ).astype(np.float32)

    original_sharpness = (
        calculate_sharpness(original)
    )

    restored_sharpness = (
        calculate_sharpness(restored)
    )

    sharpness_ratio = (
        (restored_sharpness + 1)
        /
        (original_sharpness + 1)
    )

    # Limit the reward for excessive
    # sharpness amplification

    sharpness_reward = np.log(
        min(sharpness_ratio, 6.0)
    )

    excessive_sharpness = max(
        0.0,
        np.log(sharpness_ratio / 6.0)
    )

    # Reblur the restored image.
    # It should resemble the input.

    reblurred = cv2.filter2D(
        restored_gray,
        -1,
        kernel
    )

    consistency_error = float(
        np.mean(
            np.abs(
                original_gray - reblurred
            )
        ) / 255.0
    )

    change = float(
        np.mean(
            np.abs(
                original_gray - restored_gray
            )
        ) / 255.0
    )

    original_noise = estimate_noise(original)

    restored_noise = estimate_noise(restored)

    noise_penalty = max(
        0.0,
        restored_noise - original_noise
    ) / 10.0

    original_clipping = np.mean(
        (original <= 1) | (original >= 254)
    )

    restored_clipping = np.mean(
        (restored <= 1) | (restored >= 254)
    )

    clipping_penalty = max(
        0.0,
        restored_clipping - original_clipping
    )

    score = (
        0.65 * sharpness_reward
        - 0.8 * excessive_sharpness
        - 8.0 * consistency_error
        - 2.0 * change
        - 0.5 * noise_penalty
        - 3.0 * clipping_penalty
    )

    return float(score)


# ==========================================
# GAUSSIAN RESTORATION
# ==========================================

def restore_gaussian_blur(
    image,
    kernel_size=9,
    sigma=2.0,
    balance=0.01
):

    kernel = gaussian_kernel(
        kernel_size, sigma
    )

    return wiener_deconvolution(
        image, kernel, balance
    )


# ==========================================
# MOTION RESTORATION
# ==========================================

def restore_motion_blur(
    image,
    kernel_size=15,
    angle=0,
    balance=0.01
):

    kernel = motion_kernel(
        kernel_size, angle
    )

    return wiener_deconvolution(
        image, kernel, balance
    )


# ==========================================
# ADAPTIVE RESTORATION
# ==========================================

def adaptive_restore(
    image,
    blur_type
):

    if blur_type == "sharp":

        return {
            "image": image.copy(),
            "parameters": {},
            "candidates": [],
            "method": "No Restoration Required",
            "score": 0.0
        }

    if blur_type not in [
        "motion_blur",
        "gaussian_blur"
    ]:

        raise ValueError(
            "Unsupported blur type."
        )

    # Search on a smaller preview
    # to reduce computation time.

    from modules import ranking

    if ranking.MODEL.is_file():
        return ranking.restore(image, blur_type)

    height, width = image.shape[:2]

    scale = min(
        1.0, 384.0 / max(height, width)
    )

    preview = cv2.resize(
        image,
        (
            max(1, round(width * scale)),
            max(1, round(height * scale))
        ),
        interpolation=cv2.INTER_AREA
    )

    balances = [0.01, 0.03, 0.05]

    candidates = []

    best_score = 0.0

    best_parameters = None

    def test_candidate(kernel, parameters):

        nonlocal best_score
        nonlocal best_parameters

        restored = wiener_deconvolution(
            preview,
            kernel,
            parameters["balance"]
        )

        score = restoration_score(
            preview,
            restored,
            kernel
        )

        candidates.append({
            **parameters,
            "score": score,
            "sharpness": calculate_sharpness(
                restored
            )
        })

        if score > best_score:

            best_score = score

            best_parameters = parameters.copy()

    if blur_type == "motion_blur":

        estimated = estimate_motion_parameters(
            preview
        )

        estimated_angle = estimated["angle"]

        estimated_size = estimated["kernel_size"]

        angles = sorted(set(
            list(range(0, 180, 30))
            +
            [
                estimated_angle,
                (estimated_angle - 15) % 180,
                (estimated_angle + 15) % 180
            ]
        ))

        sizes = sorted(set([
            max(3, estimated_size - 4),
            estimated_size,
            estimated_size + 4
        ]))

        for size in sizes:

            for angle in angles:

                kernel = motion_kernel(
                    size, angle
                )

                for balance in balances:

                    test_candidate(
                        kernel,
                        {
                            "kernel_size": size,
                            "angle": angle,
                            "balance": balance
                        }
                    )

    else:

        estimated = (
            estimate_gaussian_parameters(preview)
        )

        sizes = sorted(set([
            max(
                3,
                estimated["kernel_size"] - 4
            ),
            estimated["kernel_size"],
            estimated["kernel_size"] + 4
        ]))

        sigmas = sorted(set([
            max(0.5, estimated["sigma"] - 1),
            estimated["sigma"],
            estimated["sigma"] + 1
        ]))

        for size in sizes:

            for sigma in sigmas:

                kernel = gaussian_kernel(
                    size, sigma
                )

                for balance in balances:

                    test_candidate(
                        kernel,
                        {
                            "kernel_size": size,
                            "sigma": sigma,
                            "balance": balance
                        }
                    )

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    if best_parameters is None:

        return {
            "image": image.copy(),
            "parameters": {},
            "candidates": candidates[:10],
            "method": "Original Image Retained",
            "score": 0.0
        }

    # Convert preview kernel parameters
    # back to the original image scale.

    full_parameters = best_parameters.copy()

    full_size = max(
        3,
        round(
            best_parameters["kernel_size"] / scale
        )
    )

    if full_size % 2 == 0:
        full_size += 1

    max_size = min(height, width)

    if max_size % 2 == 0:
        max_size -= 1

    full_size = min(
        full_size,
        max(3, max_size)
    )

    full_parameters["kernel_size"] = full_size

    if blur_type == "motion_blur":

        kernel = motion_kernel(
            full_size,
            full_parameters["angle"]
        )

        method = "Adaptive Motion Wiener"

    else:

        full_parameters["sigma"] = (
            best_parameters["sigma"] / scale
        )

        kernel = gaussian_kernel(
            full_size,
            full_parameters["sigma"]
        )

        method = "Adaptive Gaussian Wiener"

    result = wiener_deconvolution(
        image,
        kernel,
        full_parameters["balance"]
    )

    final_score = restoration_score(
        image,
        result,
        kernel
    )

    if final_score <= 0:

        result = image.copy()

        method = "Original Image Retained"

        full_parameters = {}

    return {
        "image": result,
        "parameters": full_parameters,
        "candidates": candidates[:10],
        "method": method,
        "score": max(0.0, final_score)
    }


# ==========================================
# AUTOMATIC AI-BASED RESTORATION
# ==========================================

def automatic_restore(
    image,
    balance=0.01,
    gaussian_size=9,
    gaussian_sigma=2.0,
    motion_size=15,
    motion_angle=0,
    adaptive=True
):

    start = time.perf_counter()

    prediction = predict_blur(image)

    blur_type = prediction["prediction"]

    restoration_start = time.perf_counter()

    parameters = {}

    candidates = []

    score = None

    if adaptive:

        adaptive_result = adaptive_restore(
            image,
            blur_type
        )

        result = adaptive_result["image"]

        method = adaptive_result["method"]

        parameters = adaptive_result["parameters"]

        candidates = adaptive_result["candidates"]

        score = adaptive_result["score"]

    elif blur_type == "gaussian_blur":

        result = restore_gaussian_blur(
            image,
            gaussian_size,
            gaussian_sigma,
            balance
        )

        method = "Gaussian Wiener Deconvolution"

        parameters = {
            "kernel_size": gaussian_size,
            "sigma": gaussian_sigma,
            "balance": balance
        }

    elif blur_type == "motion_blur":

        result = restore_motion_blur(
            image,
            motion_size,
            motion_angle,
            balance
        )

        method = "Motion Wiener Deconvolution"

        parameters = {
            "kernel_size": motion_size,
            "angle": motion_angle,
            "balance": balance
        }

    else:

        result = image.copy()

        method = "No Restoration Required"

    restoration_time = (
        time.perf_counter() - restoration_start
    ) * 1000

    original_sharpness = calculate_sharpness(
        image
    )

    restored_sharpness = calculate_sharpness(
        result
    )

    if original_sharpness > 0:

        improvement = (
            (
                restored_sharpness
                - original_sharpness
            )
            / original_sharpness
        ) * 100

    else:

        improvement = None

    return {
        "image": result,
        "blur_type": blur_type,
        "display_name": prediction["display_name"],
        "confidence": prediction["confidence"],
        "method": method,
        "parameters": parameters,
        "candidates": candidates,
        "quality_score": score,
        "original_sharpness": original_sharpness,
        "restored_sharpness": restored_sharpness,
        "sharpness_improvement": improvement,
        "classification_time": prediction[
            "processing_time"
        ],
        "restoration_time": restoration_time,
        "processing_time": (
            time.perf_counter() - start
        ) * 1000
    }
