
import cv2
import numpy as np


# ==========================================
# FAST FOURIER TRANSFORM
# ==========================================

def calculate_fft(image):

    if image.ndim == 3:

        gray = cv2.cvtColor(
            image, cv2.COLOR_RGB2GRAY
        )

    else:

        gray = image

    fft = np.fft.fft2(gray)

    shifted = np.fft.fftshift(fft)

    magnitude = np.log1p(
        np.abs(shifted)
    )

    spectrum = cv2.normalize(
        magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return spectrum.astype(np.uint8)


# ==========================================
# GAUSSIAN FREQUENCY MASK
# ==========================================

def create_frequency_mask(
    shape,
    cutoff=30,
    filter_type="Low Pass"
):

    rows, cols = shape[:2]

    y = np.arange(rows) - rows // 2

    x = np.arange(cols) - cols // 2

    xx, yy = np.meshgrid(x, y)

    distance_squared = xx ** 2 + yy ** 2

    cutoff = max(float(cutoff), 1.0)

    low_pass = np.exp(
        -distance_squared
        / (2 * cutoff ** 2)
    )

    if filter_type == "Low Pass":

        return low_pass

    elif filter_type == "High Pass":

        return 1.0 - low_pass

    else:

        raise ValueError(
            "Invalid frequency filter type."
        )


# ==========================================
# FREQUENCY FILTERING
# ==========================================

def frequency_filter(
    image,
    cutoff=30,
    filter_type="Low Pass"
):

    mask = create_frequency_mask(
        image.shape,
        cutoff,
        filter_type
    )

    def filter_channel(channel):

        fft = np.fft.fft2(channel)

        shifted = np.fft.fftshift(fft)

        filtered = shifted * mask

        inverse = np.fft.ifftshift(
            filtered
        )

        result = np.fft.ifft2(
            inverse
        ).real

        return result

    if image.ndim == 3:

        result = np.stack(
            [
                filter_channel(image[:, :, i])
                for i in range(image.shape[2])
            ],
            axis=-1
        )

    else:

        result = filter_channel(image)

    if filter_type == "High Pass":

        result = np.abs(result)

        result = cv2.normalize(
            result,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

    return np.clip(
        result, 0, 255
    ).astype(np.uint8)


# ==========================================
# FREQUENCY DOMAIN SHARPENING
# ==========================================

def frequency_sharpen(
    image,
    cutoff=30,
    strength=1.0
):

    high_pass = create_frequency_mask(
        image.shape,
        cutoff,
        "High Pass"
    )

    mask = 1.0 + strength * high_pass

    def sharpen_channel(channel):

        fft = np.fft.fft2(channel)

        shifted = np.fft.fftshift(fft)

        filtered = shifted * mask

        inverse = np.fft.ifftshift(
            filtered
        )

        result = np.fft.ifft2(
            inverse
        ).real

        return result

    if image.ndim == 3:

        result = np.stack(
            [
                sharpen_channel(image[:, :, i])
                for i in range(image.shape[2])
            ],
            axis=-1
        )

    else:

        result = sharpen_channel(image)

    return np.clip(
        result, 0, 255
    ).astype(np.uint8)
