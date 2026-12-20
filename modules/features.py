
import cv2
import numpy as np

from skimage.feature import (
    local_binary_pattern,
    graycomatrix,
    graycoprops
)


# ==========================================
# SHAPE FEATURES
# ==========================================

def extract_shape_features(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    if np.count_nonzero(binary) > binary.size / 2:
        binary = cv2.bitwise_not(binary)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = [
        c for c in contours
        if cv2.contourArea(c) > 10
    ]

    output = image.copy()

    cv2.drawContours(
        output,
        contours,
        -1,
        (0, 255, 0),
        2
    )

    areas = []
    perimeters = []
    circularities = []

    for contour in contours:

        area = cv2.contourArea(contour)

        perimeter = cv2.arcLength(
            contour, True
        )

        areas.append(area)
        perimeters.append(perimeter)

        if perimeter > 0:

            circularity = (
                4 * np.pi * area / perimeter ** 2
            )

            circularities.append(circularity)

    features = {
        "Contour Count": len(contours),
        "Total Area": sum(areas),
        "Average Area": (
            np.mean(areas) if areas else 0
        ),
        "Average Perimeter": (
            np.mean(perimeters) if perimeters else 0
        ),
        "Average Circularity": (
            np.mean(circularities)
            if circularities else 0
        )
    }

    return features, output


# ==========================================
# TEXTURE FEATURES
# ==========================================

def extract_texture_features(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    quantized = (gray // 8).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=[1],
        angles=[
            0,
            np.pi / 4,
            np.pi / 2,
            3 * np.pi / 4
        ],
        levels=32,
        symmetric=True,
        normed=True
    )

    features = {}

    for name in [
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation"
    ]:

        features[name.capitalize()] = float(
            graycoprops(glcm, name).mean()
        )

    return features


# ==========================================
# LOCAL BINARY PATTERN
# ==========================================

def extract_lbp(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    lbp = local_binary_pattern(
        gray,
        P=8,
        R=1,
        method="uniform"
    )

    histogram, _ = np.histogram(
        lbp.ravel(),
        bins=10,
        range=(0, 10)
    )

    histogram = histogram.astype(float)

    histogram /= histogram.sum() + 1e-10

    return lbp.astype(np.uint8), histogram


# ==========================================
# COLOUR FEATURES
# ==========================================

def extract_colour_features(image):

    features = {}

    for index, name in enumerate(
        ["Red", "Green", "Blue"]
    ):

        channel = image[:, :, index]

        features[f"{name} Mean"] = float(
            np.mean(channel)
        )

        features[f"{name} Std Dev"] = float(
            np.std(channel)
        )

    return features


# ==========================================
# BLUR FEATURES
# ==========================================

def extract_blur_features(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    edges = cv2.Canny(
        gray,
        50,
        150
    )

    edge_density = (
        np.count_nonzero(edges) / edges.size
    )

    return {
        "Laplacian Variance": float(laplacian),
        "Edge Density": float(edge_density)
    }


# ==========================================
# COMBINED FEATURE EXTRACTION
# ==========================================

def extract_all_features(image):

    shape, _ = extract_shape_features(image)

    texture = extract_texture_features(image)

    colour = extract_colour_features(image)

    blur = extract_blur_features(image)

    _, histogram = extract_lbp(image)

    features = {
        **shape,
        **texture,
        **colour,
        **blur
    }

    for index, value in enumerate(histogram):

        features[f"LBP_{index}"] = float(value)

    return features
