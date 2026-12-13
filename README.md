# TrueSky AI

**AI-assisted astrophotography processing and natural night-sky photo enhancement.**

[Open the live application](https://truesky-ai.streamlit.app/) | [Usage guide](docs/USAGE.md) | [Source layout](docs/REPOSITORY_LAYOUT.md) | [Validation evidence](validation/current_release.json) | [Model card](MODEL_CARD.md)

TrueSky AI is a CPU-based hackathon prototype for astronomical calibration, image registration, disk-backed stacking, transient-line candidate rejection, background correction and neural visual enhancement. The original public Streamlit application now includes an observatory-themed interface, a natural single-photo mode and resource-aware input validation.

## Features

- Astronomical starfield interface and an optional night-sky visual finish with exposure, color, contrast and noise controls.
- Automatic natural-photo processing for individual rendered smartphone and DSLR photographs: preserve the original exposure and color, avoid forced astronomical stretching, and apply gentle edge-aware denoising.
- Scientific FITS workflow with optional BIAS, DARK and FLAT masters; alignment, stacking, transient-line rejection, and a bundled trained residual CNN.
- Individual image and ZIP uploads, grayscale/RGB processing, and PNG, FITS and JSON output.
- 500 MB per-file upload configuration, duplicate ZIP-path rejection, input-dimension checks and estimates of available memory and temporary disk.
- CPU inference using the bundled ONNX model. No paid AI API or runtime model download.

## Run locally (Windows)

Download or clone the **entire current repository**, not just the original embedded release archive. Install Python 3.12, open PowerShell in the repository root, then run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Keep the terminal running. The same entry point is used for the hosted application. The original scientific release is extracted by the entry point; the latest enhancements are applied by the repository's current Python modules.

## Repository structure

| File or folder | Purpose |
|---|---|
| `app.py` | Current Streamlit entry point and astronomical interface |
| `photo_quality.py` | Natural single-photo mode, input handling and verified release adapter |
| `visual_finish.py` | Optional display-only adjustments and PNG output |
| `capacity_guard.py` | Header, geometry and resource checks before processing |
| `.streamlit/config.toml` | Theme and 500 MB upload setting |
| `TrueSky_AI_GitHub_Ready.zip` | Immutable original scientific engine, model weights, synthetic demo and training/test assets |
| `requirements.txt` | Runtime Python dependencies |
| `docs/` | Current usage and repository layout documentation |
| `validation/` | Current release evidence and M13-scale stress test report |
| `.github/workflows/` | Automated regression and diagnostic test definitions |

The archive is retained intentionally to preserve the verified engine and trained model. The current app is the combination of the archive and the updated root modules. See the [source layout](docs/REPOSITORY_LAYOUT.md) for details.

## Validation status

| Test | Observed result |
|---|---|
| Three-round compatibility audit | 566 checks passed per round; 9 native RAW cases skipped per round |
| Three-round isolated browser audit | 12/12 upload and export scenarios passed |
| Capacity-guard regression | 566 checks passed; 4/4 ordinary browser scenarios passed |
| Real public astronomical examples | Smartphone and DSLR photographs, Horsehead Nebula FITS and five public M13 FITS exposures processed |
| M13-scale stress test | 40 synthetic 3008 × 3008 exposures; calibration, alignment, stacking and CNN enhancement passed |
| Public Streamlit smoke test | Small synthetic photo upload, processing and PNG download passed before the final capacity-guard update |
| Exact decimal 500 MB upload | 500,000,000-byte padded ZIP uploaded, processed and exported in an isolated browser test |
| Exact 500 MiB upload | 524,288,000-byte browser transfer was rejected in an isolated test |

The [validation record](validation/current_release.json) links the actual test runs and identifies the revisions tested. The latest capacity-guard source passed isolated testing; a repeat public-server test of that final revision and a maximum-size live Streamlit upload remain unverified.

## Input formats and resource limits

Use FITS for telescope data or JPG/JPEG, PNG, BMP, TIF/TIFF for rendered photographs. Native camera RAW formats are optional and are **not verified on the hosted installation**; convert them to 16-bit TIFF first. A large compressed ZIP does not guarantee the host has enough memory for decompressed images and outputs. Large observations may require local processing at full resolution. The application does not silently downsample scientific data to fit the server.

## Scientific integrity and provenance

The CNN has 2,845 trained parameters and was trained from scratch on 12,800 simulated astronomical patches. It is not a generative sky model. Natural single-photo mode uses conservative conventional photographic denoising rather than the CNN. For scientific inspection retain the calibrated stack and original observations. The visually enhanced result is not a substitute for independently validated photometry.

The original raw telescope dataset and externally sourced photographs are not redistributed in this repository. A synthetic demonstration dataset and original source credits are bundled in the release archive. The project was developed with ChatGPT assistance; follow the hackathon organizer's actual disclosure requirements. No software license has been selected by the owner.

**This is a tested hackathon prototype, not a guarantee of error-free operation for every input or a science-certified imaging product.**
