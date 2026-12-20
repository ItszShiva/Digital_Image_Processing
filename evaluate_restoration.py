"""Compare automatic restoration with and without the trained settings."""
from unittest.mock import patch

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
            with patch.object(ranking, "MODEL") as missing:
                missing.is_file.return_value = False
                previous = restoration.automatic_restore(image)["image"]
            trained = restoration.automatic_restore(image)["image"]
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
        print(metric, "improved over input:", (table["trained"] > table["input"]).sum(),
              "of", len(table))


if __name__ == "__main__":
    if not ranking.MODEL.is_file():
        raise SystemExit("Run train_restoration.py before evaluation.")
    evaluate()
