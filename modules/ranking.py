"""Select Wiener settings from the native-resolution blur spectrum."""
from functools import lru_cache
from pathlib import Path
import json

import cv2
import numpy as np

from modules.restoration import gaussian_kernel, motion_kernel, to_gray, wiener_deconvolution

MODEL = Path(__file__).resolve().parents[1] / "models" / "wiener_ranker.json"
N = 192
F = np.fft.fftfreq(N)[::3]
RADIUS = np.hypot(F[:, None], F)
MASK = (RADIUS > .04) & (RADIUS < .48)


def kernel_for(params):
    if "angle" in params:
        return motion_kernel(params["kernel_size"], params["angle"])
    return gaussian_kernel(params["kernel_size"], params["sigma"])


def signature(values):
    values = np.log(np.maximum(values, .008))
    values -= values.mean()
    return (values / max(np.linalg.norm(values), 1e-8)).astype(np.float32)


@lru_cache(maxsize=2)
def bank(kind):
    if kind == "motion_blur":
        options = [dict(kernel_size=k, angle=a) for k in range(5, 28, 2)
                   for a in range(0, 180, 2)]
    else:
        options = [dict(kernel_size=k, sigma=i / 4) for k in range(5, 24, 2)
                   for i in range(3, 22)]
    rows = []
    for option in options:
        response = np.abs(np.fft.fft2(kernel_for(option), s=(64, 64)))
        rows.append(signature(response[MASK]))
    return options, np.stack(rows)


def crop_origin(gray):
    y, x = np.subtract(gray.shape, N)
    return max([(y//2, x//2), (0, 0), (y, 0), (0, x), (y, x)],
               key=lambda ij: cv2.Laplacian(
                   gray[ij[0]:ij[0]+N, ij[1]:ij[1]+N], cv2.CV_32F).var())


def preview(image):
    # Keep blur width in pixels. Prefer the most textured of five crops.
    gray = to_gray(image)
    h, w = gray.shape
    if min(h, w) < N:
        gray = cv2.copyMakeBorder(gray, 0, max(0, N-h), 0, max(0, N-w),
                                  cv2.BORDER_REFLECT_101)
    y, x = crop_origin(gray)
    return gray[y:y+N, x:x+N]


def spectrum_signature(patch):
    window = np.outer(np.hanning(N), np.hanning(N))
    spectrum = np.abs(np.fft.fft2((patch - patch.mean()) * window))[::3, ::3]
    # Compensate for the approximate 1/f amplitude falloff in natural images.
    measured = (spectrum * RADIUS)[MASK]
    measured /= max(np.percentile(measured, 95), 1e-6)
    return signature(measured)


def spectral_features(image):
    measured = spectrum_signature(preview(image))
    result = {}
    for kind in ("gaussian_blur", "motion_blur"):
        _, templates = bank(kind)
        scores = np.einsum("ij,j->i", templates, measured)
        result[kind + "_fit"] = float(scores.max())
    result["fit_difference"] = result["gaussian_blur_fit"] - result["motion_blur_fit"]
    return result


def candidates(image, kind):
    patch = preview(image)
    options, templates = bank(kind)
    scores = np.einsum("ij,j->i", templates, spectrum_signature(patch))
    lap = cv2.Laplacian(patch, cv2.CV_32F).var()
    for idx in np.argsort(-scores)[:3]:
        option = options[idx]
        kernel = kernel_for(option)
        for balance in (.0003, .0015, .006, .025):
            output = wiener_deconvolution(patch, kernel, balance)
            reblur = cv2.filter2D(output, -1, kernel)
            sharp = cv2.Laplacian(output, cv2.CV_32F).var()
            delta = cv2.absdiff(output, patch)
            features = [
                int("angle" in option), option["kernel_size"], option.get("sigma", 0),
                balance, scores[idx], scores.max()-scores[idx], patch.std(), lap,
                sharp, (sharp+1)/(lap+1), delta.mean(), delta.std(),
                cv2.absdiff(reblur, patch).mean(), np.mean((output==0)|(output==255))
            ]
            yield {**option, "balance": balance}, features, output


@lru_cache(maxsize=1)
def load_forest():
    return json.loads(MODEL.read_text(encoding="utf8"))


def predict_gain(features, forest=None):
    # Plain numeric trees avoid pickle compatibility issues across sklearn versions.
    estimates = []
    for tree in (load_forest() if forest is None else forest):
        node = tree[0]
        while len(node) > 1:
            feature, threshold, left, right = node
            node = tree[left if features[feature] <= threshold else right]
        estimates.append(node[0])
    return float(np.mean(estimates))


def restore(image, kind):
    ranked = []
    for params, features, _ in candidates(image, kind):
        ranked.append(dict(**params, native_pixels=True, score=predict_gain(features),
                           sharpness=float(features[8])))
    ranked.sort(key=lambda p: p["score"], reverse=True)
    best = ranked[0]
    apply = best["score"] > 0 and best["sharpness"] > 0
    params = {k: v for k, v in best.items() if k not in ("score", "sharpness", "native_pixels")}
    if apply:
        from modules.refinement import enhance
        result, params, method = enhance(image, params, preview(image))
    else:
        result, method = image.copy(), "Original Image Retained"
    return dict(image=result, parameters=params if apply else {}, candidates=ranked[:10],
                method=method, score=max(0., best["score"]))
