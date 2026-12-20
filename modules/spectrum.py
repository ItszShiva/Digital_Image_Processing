"""Native-resolution spectrum fitting for Gaussian and motion kernels."""

import cv2
import numpy as np
from functools import lru_cache


@lru_cache(maxsize=1)
def gaussian_bank(n):
    options = []
    curves = []
    for size in range(5, 26, 2):
        for i in range(18, 105):
            sigma = i / 20
            k = cv2.getGaussianKernel(size, sigma).ravel()
            response = abs(np.fft.rfft(k, n=n)) ** 2
            # Account for leakage into adjacent bins from the Hann window.
            smooth = (
                np.convolve(np.pad(response, 1, mode="reflect"), [1, 4, 1], "valid") / 6
            )
            curves.append(smooth)
            options.append((size, sigma))
    return options, np.array(curves, np.float32)


def gaussian_fit(patch):
    """Fit a separable PSF with a 1/f² image prior and quantization floor."""
    n = len(patch)
    window = np.outer(np.hanning(n), np.hanning(n))
    power = (
        np.mean(
            [abs(np.fft.fft2((c - c.mean()) * window)) ** 2 for c in cv2.split(patch)],
            axis=0,
        )
        / (window**2).sum()
    )
    f = np.arange(n // 2 + 1)
    # Use both diagonals, avoiding the strong axial bias in natural scenes.
    u, v = np.meshgrid(f[1::3], f[1::3])
    r2 = (u**2 + v**2) / n**2
    keep = (r2 > 0.025**2) & (r2 < 0.5**2)
    u, v, r2 = u[keep], v[keep], r2[keep].astype(np.float32)
    obs = ((power[u, v] + power[-u, v]) * 0.5).astype(np.float32)
    options, curves = gaussian_bank(n)
    psd = (curves[:, u] * curves[:, v]) / r2
    noise = 0.083
    low = r2 < 0.075**2
    scale = np.median(obs[low] / psd[:, low], axis=1) / 0.92
    prediction = psd * scale[:, None] + noise
    loss = np.mean(np.log(prediction) + np.minimum(obs / prediction, 30), axis=1)
    idx = int(loss.argmin())
    size, sigma = options[idx]
    return size, sigma, float(scale[idx])


def gaussian_wiener(image, size, sigma, scale, noise=0.085):
    h, w = image.shape[:2]
    shape = (2 * h - 2, 2 * w - 2)
    taps = cv2.getGaussianKernel(size, sigma).ravel()

    def response(n):
        return np.fft.fft(np.roll(np.pad(taps, (0, n - size)), -(size // 2))).real

    transfer = np.outer(response(shape[0]), response(shape[1]))
    radius = np.fft.fftfreq(shape[0])[:, None] ** 2 + np.fft.fftfreq(shape[1]) ** 2
    weights = transfer / (transfer**2 + noise * radius / max(scale, 0.001))

    def solve(channel):
        padded = np.pad(channel, ((0, h - 2), (0, w - 2)), mode="reflect")
        return np.fft.ifft2(np.fft.fft2(padded) * weights).real[:h, :w]

    result = cv2.merge([solve(c) for c in cv2.split(image)])
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def motion_fit(patch, params):
    """Fit the angle and length by minimizing the spectral likelihood loss."""
    from modules.restoration import motion_kernel

    n = len(patch)
    f = np.fft.fftfreq(n)
    radius = np.hypot(f[:, None], f)
    mask = (radius > 0.04) & (radius < 0.48)
    window = np.outer(np.hanning(n), np.hanning(n))
    power = abs(np.fft.fft2((patch - patch.mean()) * window)) ** 2 / (window**2).sum()
    obs = (power * radius**2)[mask]

    def loss(size, angle):
        kernel = motion_kernel(size, angle % 180)
        response = abs(np.fft.fft2(kernel, s=patch.shape)) ** 2
        response = cv2.sepFilter2D(
            response, -1, np.array([1.0, 4.0, 1.0]) / 6, np.array([1.0, 4.0, 1.0]) / 6
        )
        psd = response[mask]
        ratio = obs / (psd + 0.00015)
        return np.log(max(ratio.mean(), 1e-12)) + np.log(psd + 0.00015).mean()

    k = params["kernel_size"]
    a = params["angle"]
    _, s, b = min(
        (loss(size, a + i * 0.5), size, a + i * 0.5)
        for size in range(max(k - 4, 5), min(29, k + 4) + 1, 2)
        for i in range(-5, 6)
    )
    _, b = min((loss(s, b + i * 0.05), b + i * 0.05) for i in range(-6, 7))
    return dict(kernel_size=s, angle=round(b % 180, 3))


def multiscale(image, strength):
    """Local Wiener gain on two bands. Protect texture with a noise ceiling."""
    channels = []
    for channel in cv2.split(image):
        out = channel.astype(np.float32)
        for sigma, ceiling in ((1.0, 8.0), (2.0, 2.0)):
            low = cv2.GaussianBlur(out, (0, 0), sigma)
            detail = out - low
            power = cv2.boxFilter(detail**2, -1, (7, 7))
            floor = min(float(np.percentile(power, 15)), ceiling * strength)
            gain = np.maximum(0.0, 1 - 1.25 * floor / (power + 0.1))
            # Boost only supported edge contrast and cap the added intensity.
            out = low + detail * gain + np.clip(0.07 * detail * gain**2, -1.5, 1.5)
        channels.append(out)
    result = cv2.merge(channels)
    if result.ndim == 3:
        # Suppress chromatic speckles without smoothing luminance detail.
        chroma = result - result.mean(axis=2, keepdims=True)
        high = chroma - cv2.GaussianBlur(chroma, (7, 7), 1.25)
        variance = cv2.boxFilter(high**2, -1, (5, 5))
        result -= high * np.minimum(1.0, 22 * strength / (variance + 0.1))
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)
