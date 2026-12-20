"""Compare the same trained Wiener selection before and after refinement."""

import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from modules import ranking, restoration
from train_restoration import KINDS, read, split


def evaluate():
    rows = []
    for name in split()[1]:
        reference = read("sharp", name)
        for kind in KINDS:
            image = read(kind, name)
            result = restoration.automatic_restore(image)
            trained = result["image"]
            previous = image
            if result["parameters"] and result["candidates"]:
                best = result["candidates"][0]
                previous = restoration.wiener_deconvolution(
                    image, ranking.kernel_for(best), best["balance"]
                )
            for method, output in (("input", image), ("previous", previous),
                                   ("trained", trained)):
                rows.append({
                    "source": name, "blur": kind, "method": method,
                    "SSIM": structural_similarity(reference, output, channel_axis=2),
                    "PSNR": peak_signal_noise_ratio(reference, output),
                    "unchanged": np.array_equal(image, output)
                })
    results = pd.DataFrame(rows)
    print(results.groupby(["blur", "method"])[["SSIM", "PSNR", "unchanged"]].mean())
    for metric in ("SSIM", "PSNR"):
        table = results.pivot(index=["source", "blur"], columns="method", values=metric)
        for baseline in ("input", "previous"):
            print(metric, "improved over", baseline,
                  (table["trained"] > table[baseline]).sum(), "of", len(table))


if __name__ == "__main__":
    if not ranking.MODEL.is_file():
        raise SystemExit("Run train_restoration.py before evaluation.")
    evaluate()
