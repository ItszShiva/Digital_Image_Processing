# Multi-scale restoration

Run `python -m streamlit run app.py`, open Automatic Restoration and upload
`dataset/motion_blur/image_00005.png`. For this example the method reads
**Adaptive Wiener + Richardson-Lucy**. The optional comparison in the app shows
the initial Wiener candidate from this run.

![Blurred input, previous version, multi-scale result, sharp reference](wolf-multiscale.png)

The four panels show the input, commit 3d474a6, the new result and the sharp
reference, from left to right. The reference was used only for scoring.

## Comparison with 3d474a6

| RGB images | Earlier SSIM | New SSIM | Earlier PSNR (dB) | New PSNR (dB) |
|---|---:|---:|---:|---:|
| 20 motion | 0.861 | 0.919 | 28.61 | 31.27 |
| 20 Gaussian | 0.762 | 0.809 | 24.59 | 25.87 |
| Wolf (included in motion) | 0.872 | 0.917 | 28.21 | 30.33 |

We used the same 20 source names returned by `train_restoration.split()[1]`
for both versions. These sources were excluded from training but used during
development to tune the pipeline. The comparison is a development benchmark.
SSIM increased on 36 inputs. Gaussian examples 11, 40 and 84 scored slightly
lower and 46 was unchanged. New blur and noise combinations on ten of the
same sources also improved over their blurred inputs. Real camera blur can
vary across the scene and may give different results.

To reproduce the version comparison, run `python evaluate_restoration.py`
in each revision and compare the **trained** rows across runs. The **previous**
rows in that script measure the initial Wiener candidate within the same run.
The accompanying CSV lists RGB scores against each matching sharp reference.

## Changes

The noise forest uses 1,920 synthetic variants of the 80 training sources.
The motion path searches nearby angles and kernel lengths and stops
Richardson-Lucy updates when corrections become small. The Gaussian path
checks a spectral fit against the classifier pipeline's initial width and
uses a conservative fallback when the fit is uncertain. Two local Wiener
passes reduce noise while preserving edges. Colour smoothing is limited
where the local colour variation is high. Processing large photos may take
longer than the previous version.
