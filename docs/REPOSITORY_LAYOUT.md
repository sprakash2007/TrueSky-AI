# Repository and bundled source layout

## Current application source

The repository root is the current runnable application. The original scientific archive is a deliberately immutable dependency, not an outdated release to run instead of the current entry point.

```text
TrueSky-AI/
  app.py
  photo_quality.py
  visual_finish.py
  capacity_guard.py
  requirements.txt
  .streamlit/config.toml
  TrueSky_AI_GitHub_Ready.zip
  README.md
  MODEL_CARD.md
  docs/
    USAGE.md
    REPOSITORY_LAYOUT.md
  validation/
    current_release.json
    stress_m13_scale_result.json
  .github/workflows/
    natural-photo-qa.yml
    final-capacity-qa.yml
    public-diagnostics.yml
```

This shows the principal current application files and new documentation; other previously published files are retained. The root `engine.py` is retained for source inspection. At runtime the entry point puts the packaged release directory first on the Python import path so the engine and its ONNX weights resolve together.

## Original engine archive

The root archive `TrueSky_AI_GitHub_Ready.zip` (2,884,642 bytes) contains:

```text
app.py
engine.py
models/
  training.json
  truesky_residual.npz
  truesky_residual.onnx
demo/
  Synthetic_Quick_Demo.zip
  generate_synthetic_demo.py
  synthetic_contaminated.png
  synthetic_enhanced.png
  synthetic_stack.png
docs/
  Architecture.png
  REQUIREMENTS_AND_EVIDENCE.md
  SOURCE_CREDITS.txt
  Submission_Abstract.txt
  USAGE.md
validation/
  DSLR_optimization_report.json
  DSLR_report.json
  M13_Telescope_report.json
  Smartphone_report.json
  final_engine_retest.json
  release_checks.json
  synthetic_quick_demo_report.json
self_test.py
train_model.py
requirements.txt
requirements-training.txt
launch_local.py
START_TrueSky_AI.bat
TEST_TrueSky_AI.bat
MODEL_CARD.md
README.md
SHA256_MANIFEST.json
.streamlit/config.toml
test_report.json
```

Original archive reports, launcher, and usage notes describe the historical V4.0.1 release. The updated root modules and current documentation supersede its application instructions. The archived reports are retained as historical evidence, not represented as fresh tests of the updated interface.

| Integrity check | Value |
|---|---|
| Archive Git blob SHA | `a104b13d7ee7a19b6b3b6f7feb49b052f953e002` |
| Archive SHA-256 | `38595002ab9dc05a0d4728eb592973fc81b99a024b8b635d85a7dbf490b4e312` |
| Packaged app SHA-256 | `af08eb7b310d38b4789a0ef005b22bd4eccb829c6aa25327bb0dcb902e98c679` |
| Packaged engine SHA-256 | `9af38d6f6ff63a7d8470c3c33c9814f7b4af059b82622a7a390fed04ab10a8d2` |
| Bundled ONNX SHA-256 | `2dafbb7c022db3221029975ce8197f8f1679c706269363b42ebb1e28e134d22b` |

The entry point verifies the original app source and applies the current adapter. No original model weights or scientific engine files were replaced during the interface, single-photo and capacity improvements.

Download **Code → Download ZIP** from the repository to get the full current source, including the original bundled assets. Keep the archive and all root modules together. Launch the root application, not the standalone archived app.
