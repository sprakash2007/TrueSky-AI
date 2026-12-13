# TrueSky AI — current usage guide

The public application is [truesky-ai.streamlit.app](https://truesky-ai.streamlit.app/). These instructions apply to the current repository root, not the older application inside the retained release archive.

## Local installation

Use Python 3.12 and download or clone the complete repository. From the root (which contains `app.py`, `requirements.txt` and `TrueSky_AI_GitHub_Ready.zip`):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Use the local address shown in the terminal. Keep the original archive alongside the root app. Dependency installation needs internet access; inference does not require an external AI API.

## Single smartphone or DSLR photograph

1. Under LIGHT exposures choose **Individual images**.
2. Upload one rendered JPG/JPEG, PNG, BMP or TIFF photograph. Leave the telescope calibration master fields empty.
3. Choose the **Automatic · recommended** profile and automatic color selection.
4. Click **Process images**. The automatic single-photo mode retains native exposure and gently reduces noise instead of applying the astronomy stretch.
5. Inspect **Compare results**. The optional **Night-sky visual finish** offers color, exposure, contrast, saturation and noise adjustments. These modify a separate visual preview, not the calibrated stack.
6. Use **Download results** for the full-resolution enhanced PNG or the calibrated FITS product. The visual-finish panel has a separate display-size PNG download.

Conservative enhancement is intentional: a badly exposed or obstructed photograph cannot be reconstructed reliably from one image. The default photo mode does not invent stars or remove a foreground wire. For real temporal noise reduction, capture multiple matching exposures.

## Multiple telescope exposures

1. Choose ZIP archive (LIGHT images only) or Individual images. Every LIGHT must be a supported image of the same field and matching dimensions. Duplicate paths inside a ZIP are rejected.
2. Upload matching BIAS, DARK and FLAT masters separately if available. Verify acquisition metadata and units. The application cannot determine calibration validity from file names alone; dark exposure scaling is not automatic.
3. Select the automatic or manual profile as appropriate. Begin with monochrome for large FITS data to reduce memory and disk demand. Use automatic color or manual color settings when appropriate.
4. For matching exposures, alignment and sigma-clipped stacking can reject transient contamination. The CNN is used in the astronomical automatic profile. Inspect skipped frames, line candidates and diagnostics.
5. Download the **Calibrated stack** in FITS and the enhanced visual product separately. Keep the original observations and processing report.

The trained CNN and background correction can alter faint features and extended emission. Use the scientific-style profile (no AI/gradient) or the retained calibrated stack for inspection. Do not infer the origin of a detected line solely from the detector.

## Uploads, performance and unsupported files

- Configured limit: 500 MB per file. The exact 500,000,000-byte padded ZIP test passed in an isolated browser environment. The exact 524,288,000-byte transfer did not pass; a full-size public-host upload is not verified.
- Native camera RAW requires compatible optional `rawpy` support and camera-specific validation. The current hosted picker hides unavailable RAW extensions. Convert to 16-bit TIFF.
- The resource guard checks image headers, geometry, named master files and estimated memory/disk demand. It does not resize images. A rejection for insufficient memory is expected protection; use a smaller observation or process locally with sufficient RAM and temporary disk.
- Streamlit holds uploaded data and result buffers in memory. The temporary stacking cube is disk-backed, but disk backing does not eliminate all memory use.
- A 40-frame synthetic M13-scale run used about 1.95 GiB peak process RAM. That result is not a guarantee on the free public host. See [stress test](../validation/stress_m13_scale_result.json).

## Verify an installation

Use the [validation evidence](../validation/current_release.json) to review tested revisions and environments. The original release archive contains `demo/Synthetic_Quick_Demo.zip` and `self_test.py`. For the original engine self-test, extract a separate copy of the archive, install its runtime requirements in a Python environment, and run `python self_test.py` in that extracted folder. For the latest app interface, always launch the repository-root `app.py`.

No change to the public URL or hosting plan is needed. The hosted application's availability and resource budget are external constraints; this repository cannot guarantee every observation will fit.

