# TrueSky AI | V4.0.1

**An offline AI-powered astrophotography processing prototype for hackathon evaluation.**

> **Publication status:** Initial source and validation evidence are being published. The full runnable application, trained ONNX model and demo files still need to be uploaded. Do not treat this repository as a complete release until those files are present.

TrueSky AI combines astronomical image calibration, registration, disk-backed stacking, transient line rejection, broad-gradient correction and a trained four-layer residual CNN. It retains a separate unenhanced stack and runs inference locally without a paid API.

## Measured prototype results

| Test | Frames | Local background RMS reduction (overall) | Additional CNN-stage reduction | SNR proxy improvement |
|---|---:|---:|---:|---:|
| M13 telescope FITS | 40 | 91.10% | 40.00% | 10.20× |
| Smartphone JPG | 1 | 45.09% | 44.23% | 2.00× |
| DSLR JPG | 1 | 32.64% | 32.99% | 1.50× |

The overall M13 improvement includes stacking, not just neural inference. The CNN was trained on 12,800 simulated astronomical patches and has 2,845 learned parameters. The M13 test detected five line segments in one exposure; their origin is unconfirmed. The measurements describe selected background regions and estimated SNR, not science-certified photometry.

## Publication and responsible use

The original telescope dataset and external photographs are not redistributed here. The final repository will include a reproducible synthetic demo instead. For scientific inspection, use the calibrated stack and verify acquisition/calibration metadata. The AI-enhanced image is intended for visual use: noise reduction can alter real faint features, and gradient correction can flatten diffuse structures.

Code, model and documentation were developed with ChatGPT assistance. Follow the hackathon organizer's actual submission and AI-disclosure rules.

This repository is source code, not an online hosted application. No software license has been selected by the owner yet.
