"""Boundary-aware Wiener restoration with optional Richardson-Lucy refinement."""

import cv2
import numpy as np

# Recompute edge weights between conjugate-gradient solves.
DETAIL_STEPS = (36, 42, 45)


def refine(image, kernel, balance, iterations=20, rl_steps=3, detail=False):
    # Solve (H*H + balance D*D)x = H*y with reflected boundaries.
    # D measures horizontal/vertical differences. Unlike a cyclic FFT solve,
    # opposite borders cannot contaminate the image through the inverse filter.
    y = image.astype(np.float32)
    pad = kernel.shape[0] // 2
    h, w = y.shape[:2]
    if min(h, w) <= pad:
        return image.copy()

    def blur(x):
        return cv2.filter2D(x, -1, kernel, borderType=cv2.BORDER_REFLECT_101)

    def adjoint(v):
        # Fold the transpose of the reflection padding back into the field.
        z = cv2.copyMakeBorder(v, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        z = cv2.filter2D(z, -1, kernel[::-1, ::-1], borderType=cv2.BORDER_CONSTANT)
        z[pad + 1 : 2 * pad + 1] += z[:pad][::-1]
        z[h - 1 : h + pad - 1] += z[h + pad :][::-1]
        z = z[pad:-pad]
        z[:, pad + 1 : 2 * pad + 1] += z[:, :pad][:, ::-1]
        z[:, w - 1 : w + pad - 1] += z[:, w + pad :][:, ::-1]
        return z[:, pad:-pad]

    def normal(v):
        if weights is None:
            lap = cv2.Laplacian(v, -1, borderType=cv2.BORDER_REPLICATE)
            return adjoint(blur(v)) - balance * lap
        vertical, horizontal = weights
        dy = (v[1:] - v[:-1]) * vertical
        dx = (v[:, 1:] - v[:, :-1]) * horizontal
        out = adjoint(blur(v))
        out[1:] += dy
        out[:-1] -= dy
        out[:, 1:] += dx
        out[:, :-1] -= dx
        return out

    x = y.copy()
    target = adjoint(y)
    weights = None
    # The first pass estimates edges. Later passes smooth flat regions
    # more strongly, sharing edge locations across all colour channels.
    for stage, steps in enumerate(DETAIL_STEPS if detail else (iterations,)):
        if stage:

            def weight(difference):
                power = difference**2
                if power.ndim == 3:
                    power = power.mean(axis=2, keepdims=True)
                return 0.000014 + 0.02 / (6 + power)

            weights = weight(x[1:] - x[:-1]), weight(x[:, 1:] - x[:, :-1])
        r = target - normal(x)
        direction = r.copy()
        energy = cv2.norm(r, cv2.NORM_L2SQR)
        for _ in range(steps):
            if energy < 1e-8:
                break
            projected = normal(direction)
            step = energy / max(float(np.sum(direction * projected)), 1e-12)
            x += step * direction
            r -= step * projected
            updated = cv2.norm(r, cv2.NORM_L2SQR)
            direction = r + (updated / energy) * direction
            energy = updated
    np.clip(x, 0, 255, out=x)
    sensitivity = np.maximum(adjoint(np.ones_like(x)), 1e-4)
    for _ in range(rl_steps):
        ratio = (y + 2) / (blur(x) + 2)
        correction = np.clip(adjoint(ratio) / sensitivity, 0.85, 1.15)
        if np.mean(np.abs(correction - 1)) < 0.00015:
            break
        x *= correction
        np.clip(x, 0, 255, out=x)
    return np.rint(x).astype(np.uint8)


def fine_kernel(patch, params):
    """Compare local PSFs using all native FFT bins near the coarse estimate."""
    from modules.ranking import kernel_for, signature

    n = patch.shape[0]
    f = np.fft.fftfreq(n)
    radius = np.hypot(f[:, None], f)
    mask = (radius > 0.04) & (radius < 0.48)
    win = np.hanning(n)
    spectrum = np.abs(np.fft.fft2((patch - patch.mean()) * np.outer(win, win)))
    values = (spectrum * radius)[mask]
    observed = signature(values / max(np.percentile(values, 95), 1e-6))
    motion = "angle" in params
    key = "angle" if motion else "sigma"
    step = 0.25 if motion else 0.1
    scores = []
    for i in range(-6, 7):
        value = round(params[key] + i * step, 3)
        value = value % 180 if motion else max(0.5, value)
        option = {**params, key: value}
        response = np.abs(np.fft.fft2(kernel_for(option), s=patch.shape))
        scores.append((float(np.sum(signature(response[mask]) * observed)), value))
    return {**params, key: max(scores)[1]}


def enhance(image, params, patch):
    from modules import noise
    from modules.ranking import kernel_for
    from modules.restoration import wiener_deconvolution

    level = noise.estimate(patch)
    motion = "angle" in params
    from modules.spectrum import gaussian_fit, gaussian_wiener, motion_fit, multiscale

    params = params.copy()
    h, w = image.shape[:2]
    clean = level < 1.2 and min(h, w) >= 96
    spectral = False
    if clean and not motion:
        n = min(256, h, w)
        top, left = (h - n) // 2, (w - n) // 2
        size, sigma, scale = gaussian_fit(image[top : top + n, left : left + n])
        # Reject fits on low-texture areas or implausibly different widths.
        spectral = scale >= 18 and 0.7 <= sigma / params["sigma"] <= 1.35
        if spectral:
            params = dict(kernel_size=size, sigma=sigma, signal_power=scale)
    if motion and clean:
        # Near the axes, directional scene edges can dominate the spectrum.
        if abs((params["angle"] + 45) % 90 - 45) < 1:
            params = fine_kernel(patch, params)
        else:
            params = motion_fit(patch, params)
    iterative = not spectral and (motion or params["kernel_size"] < 4 * params["sigma"])
    if iterative and not (motion and clean):
        params = fine_kernel(patch, params)
    kernel = kernel_for(params)
    penalty = max(0.0, level - 0.75) ** 2 * 0.001
    # Keep the faster solver on large uploads and noisy inputs.
    detail = motion and clean and h * w <= 1024 * 1024
    if spectral:
        method = "Spectral Gaussian + multi-scale Wiener"
    elif iterative:
        params.pop("balance", None)
        params["regularization"] = (0.000065 if motion and clean else 0.00045) + penalty
        params["iterations"] = 74 if motion and clean else 32
        params["max_rl_steps"] = 6 if level < 0.75 else 2
        if detail:
            params["iterations"] = sum(DETAIL_STEPS)
            method = "Edge-aware Wiener + Richardson-Lucy"
        else:
            method = "Adaptive Wiener + Richardson-Lucy"
    else:
        params["balance"] = max(params["balance"], penalty)
        method = "Trained FFT Wiener"

    def process(tile):
        if spectral:
            return gaussian_wiener(tile, size, sigma, scale, 0.65)
        if iterative:
            return refine(
                tile,
                kernel,
                params["regularization"],
                params["iterations"],
                params["max_rl_steps"],
                detail=detail,
            )
        return wiener_deconvolution(tile, kernel, params["balance"])

    # Bound peak memory on large photos. Discard a halo around interior cuts.
    h, w = image.shape[:2]
    output = np.empty_like(image)
    halo = 4 * len(kernel)
    for i in range(0, h, 768):
        for j in range(0, w, 768):
            top, left = max(0, i - halo), max(0, j - halo)
            tile = process(image[top : i + 768 + halo, left : j + 768 + halo])
            output[i : i + 768, j : j + 768] = tile[
                i - top : i - top + 768, j - left : j - left + 768
            ]

    params["estimated_noise"] = round(level, 3)
    params["multiscale"] = iterative or spectral
    if params["multiscale"]:
        output = multiscale(output, 0.45 if detail else (1.0 if motion else 0.4))
    return output, params, method
