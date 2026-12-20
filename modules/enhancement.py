import cv2
import numpy as np
 
 
# 1. Brightness and contrast adjustment
def adjust_brightness_contrast(image, brightness=0, contrast=1.0):
    result = image.astype(np.float32)
    result = result * contrast + brightness
    return np.clip(result, 0, 255).astype(np.uint8)
 
 
# 2. Histogram equalization
def histogram_equalization(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
 
    l = cv2.equalizeHist(l)
 
    result = cv2.merge((l, a, b))
 
    return cv2.cvtColor(result, cv2.COLOR_LAB2RGB)
 
 
# 3. Adaptive histogram equalization (CLAHE)
def apply_clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
 
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
 
    l = clahe.apply(l)
 
    result = cv2.merge((l, a, b))
 
    return cv2.cvtColor(result, cv2.COLOR_LAB2RGB)
 
 
# 4. Gaussian filtering
def gaussian_filter(image, kernel_size=5):
    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        0
    )
 
 
# 5. Median filtering
def median_filter(image, kernel_size=5):
    return cv2.medianBlur(image, kernel_size)
 
 
# 6. Image sharpening
def sharpen_image(image, strength=1.0):
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
 
    return cv2.addWeighted(
        image,
        1 + strength,
        blurred,
        -strength,
        0
    )
 
 
# 7. Calculate image sharpness
def calculate_sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
 
    return cv2.Laplacian(gray, cv2.CV_64F).var()