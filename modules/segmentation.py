
import cv2
import numpy as np


# Convert RGB image to grayscale
def convert_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


# Binary thresholding
def binary_threshold(image, threshold=127):
    gray = convert_grayscale(image)

    _, result = cv2.threshold(
        gray, threshold, 255, cv2.THRESH_BINARY
    )

    return result


# Automatic Otsu thresholding
def otsu_threshold(image):
    gray = convert_grayscale(image)

    threshold, result = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return result, threshold


# Adaptive thresholding
def adaptive_threshold(image):
    gray = convert_grayscale(image)

    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )


# Canny edge detection
def canny_edge(image, low=50, high=150):
    gray = convert_grayscale(image)

    return cv2.Canny(gray, low, high)


# Sobel edge detection
def sobel_edge(image):
    gray = convert_grayscale(image)

    x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

    magnitude = np.sqrt(x ** 2 + y ** 2)

    return cv2.normalize(
        magnitude, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)


# Morphological operations
def morphological_operation(
    image, operation="Erosion",
    kernel_size=3, iterations=1
):
    binary, _ = otsu_threshold(image)

    kernel = np.ones(
        (kernel_size, kernel_size), np.uint8
    )

    if operation == "Erosion":
        return cv2.erode(
            binary, kernel, iterations=iterations
        )

    elif operation == "Dilation":
        return cv2.dilate(
            binary, kernel, iterations=iterations
        )

    elif operation == "Opening":
        return cv2.morphologyEx(
            binary, cv2.MORPH_OPEN,
            kernel, iterations=iterations
        )

    elif operation == "Closing":
        return cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE,
            kernel, iterations=iterations
        )

    elif operation == "Morphological Gradient":
        return cv2.morphologyEx(
            binary, cv2.MORPH_GRADIENT,
            kernel, iterations=iterations
        )

    return binary
