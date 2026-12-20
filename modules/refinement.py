"""Boundary-aware Wiener restoration with optional Richardson-Lucy refinement."""
import cv2
import numpy as np


def refine(image, kernel, balance, iterations=20):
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
        z[pad+1:2*pad+1] += z[:pad][::-1]
        z[h-1:h+pad-1] += z[h+pad:][::-1]
        z = z[pad:-pad]
        z[:, pad+1:2*pad+1] += z[:, :pad][:, ::-1]
        z[:, w-1:w+pad-1] += z[:, w+pad:][:, ::-1]
        return z[:, pad:-pad]

    def normal(v):
        lap = cv2.Laplacian(v, -1, borderType=cv2.BORDER_REPLICATE)
        return adjoint(blur(v)) - balance * lap

    x = y.copy()
    r = adjoint(y) - normal(x)
    direction = r.copy()
    energy = cv2.norm(r, cv2.NORM_L2SQR)
    for _ in range(iterations):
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
    for _ in range(3):
        ratio = (y + 2) / (blur(x) + 2)
        x *= np.clip(adjoint(ratio) / sensitivity, .85, 1.15)
        np.clip(x, 0, 255, out=x)
    return np.rint(x).astype(np.uint8)


def fine_kernel(patch, params):
    """Compare local PSFs using all native FFT bins near the coarse estimate."""
    from modules.ranking import kernel_for, signature

    n = patch.shape[0]
    f = np.fft.fftfreq(n)
    radius = np.hypot(f[:, None], f)
    mask = (radius > .04) & (radius < .48)
    win = np.hanning(n)
    spectrum = np.abs(np.fft.fft2((patch-patch.mean()) * np.outer(win, win)))
    values = (spectrum * radius)[mask]
    observed = signature(values / max(np.percentile(values, 95), 1e-6))
    motion = "angle" in params
    key = "angle" if motion else "sigma"
    step = .25 if motion else .1
    scores = []
    for i in range(-6, 7):
        value = round(params[key] + i * step, 3)
        value = value % 180 if motion else max(.5, value)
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
    # Broad, smoothly tapered Gaussians are well served by the FFT solution.
    # A truncated PSF or a motion trail benefits from explicit edge handling.
    iterative = motion or params["kernel_size"] < 4 * params["sigma"]
    if iterative:
        params = fine_kernel(patch, params)
    else:
        params = params.copy()
    kernel = kernel_for(params)
    penalty = max(0., level - .75) ** 2 * .001
    if iterative:
        params.pop("balance")
        params["regularization"] = (.00012 if motion else .00045) + penalty
        method = "Boundary-aware Wiener + Richardson-Lucy"
    else:
        params["balance"] = max(params["balance"], penalty)
        method = "Trained FFT Wiener"

    def process(tile):
        if iterative:
            return refine(tile, kernel, params["regularization"], iterations=32)
        return wiener_deconvolution(tile, kernel, params["balance"])

    # Bound peak memory on large photos. Discard a halo around interior cuts.
    h, w = image.shape[:2]
    output = np.empty_like(image)
    halo = 4 * len(kernel)
    for i in range(0, h, 768):
        for j in range(0, w, 768):
            top, left = max(0, i-halo), max(0, j-halo)
            tile = process(image[top:i+768+halo, left:j+768+halo])
            output[i:i+768, j:j+768] = tile[i-top:i-top+768, j-left:j-left+768]

    # Limit the edge boost to avoid amplifying noise and halos in flat areas.
    strength = .12 / (1 + level**2) if iterative else 0.0
    if not strength:
        params.update(estimated_noise=round(level, 3), sharpening=0.0)
        return output, params, method
    detail = output.astype(np.float32) - cv2.GaussianBlur(output, (5, 5), 1)
    boost = strength * np.clip(detail, -18, 18)
    output = np.clip(np.rint(output + boost), 0, 255).astype(np.uint8)
    params.update(estimated_noise=round(level, 3), sharpening=round(strength, 4))
    return output, params, method
