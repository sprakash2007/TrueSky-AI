"""Optional display-only finish for the original TrueSky V4 preview images."""
import cv2
import numpy as np


def _luminance(a):
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) if a.ndim == 3 else a


def finish_preview(preview, balance=0.65, gradient=0.30, noise=0.45,
                   contrast=1.55, exposure=0.0, saturation=1.0):
    """Return a new uint8 preview. Never modify the source or linear data."""
    src = np.asarray(preview)
    if src.dtype != np.uint8 or src.ndim not in (2, 3) or (src.ndim == 3 and src.shape[2] != 3):
        raise ValueError("Expected an 8-bit grayscale or RGB preview.")
    if min(src.shape[:2]) < 2 or max(src.shape[:2]) > 1250:
        raise ValueError("Visual finish expects a compact preview (maximum 1250 px).")
    if not all(np.isfinite(v) for v in (balance, gradient, noise, contrast, exposure, saturation)):
        raise ValueError("Non-finite visual adjustment.")
    balance, gradient, noise = [float(np.clip(v, 0, 1)) for v in (balance, gradient, noise)]
    contrast = float(np.clip(contrast, 0.7, 2.4))
    exposure = float(np.clip(exposure, -1, 1))
    saturation = float(np.clip(saturation, 0, 1.5))
    # Edge-aware smoothing reduces grain without averaging bright point sources as aggressively.
    if noise:
        smooth = cv2.bilateralFilter(src, 5, 12, 2.2)
        work = cv2.addWeighted(src, 1.0-noise, smooth, noise, 0).astype(np.float32)
    else:
        work = src.astype(np.float32)
    y = _luminance(work)
    # Estimate color cast from middle-dark pixels, not the brightest stars or black borders.
    step = max(1, int(np.sqrt(y.size / 50000)))
    ys = y[::step, ::step]
    lo, hi = np.percentile(ys, (20, 65))
    if work.ndim == 3 and balance and hi > lo:
        sample = work[::step, ::step][(ys >= lo) & (ys <= hi)]
        if len(sample) >= 16:
            med = np.median(sample, axis=0).astype(np.float32)
            neutral = float(np.dot(med, [0.299, 0.587, 0.114]))
            delta = np.clip(neutral - med, -85, 85) * balance
            weight = np.clip((245-y)/140, 0, 1) * np.clip(y/25, 0, 1)
            for k in range(3):
                work[..., k] += delta[k] * weight
            np.clip(work, 0, 255, out=work)
            y = _luminance(work)
    # Coarse, robust sky model: 40th percentile of each cell; suppress only broad variation.
    if gradient:
        h, w = y.shape
        gy, gx = min(8, h), min(8, w)
        yy, xx = np.linspace(0,h,gy+1,dtype=int), np.linspace(0,w,gx+1,dtype=int)
        coarse = np.array([[np.percentile(y[yy[i]:yy[i+1],xx[j]:xx[j+1]],40)
                            for j in range(gx)] for i in range(gy)], dtype=np.float32)
        coarse = cv2.GaussianBlur(coarse, (3,3), 0.8)
        field = cv2.resize(coarse, (w,h), interpolation=cv2.INTER_LINEAR)
        change = np.clip(field - np.median(coarse), -70, 70) * gradient
        change *= np.clip((250-y)/90, 0, 1)
        if work.ndim == 3:
            work -= change[...,None]
        else:
            work -= change
        np.clip(work,0,255,out=work)
        y = _luminance(work)
    # Monotonic display tone curve; no invented stars or inpainting.
    mapped = np.power(np.clip(y/255,0,1),contrast) * (2.0**exposure)
    np.clip(mapped,0,1,out=mapped)
    mapped *= 255
    if work.ndim == 3:
        gain = mapped / np.maximum(y, 1e-6)
        for k in range(3):
            work[...,k] = mapped + (work[...,k]-y)*gain*saturation
    else:
        work = mapped
    return np.rint(np.clip(work,0,255)).astype(np.uint8)


def render_panel(result):
    import streamlit as st
    views = result.get("views", {})
    if "stack" not in views or "enhanced" not in views:
        return
    with st.expander("Night-sky visual finish · adjust your final image", expanded=True):
        st.caption("A separate photographic finish. Your calibrated stack, AI result and linear FITS exports are not changed. Adjustments affect the display only.")
        natural = bool(result.get("photo_depth"))
        prefix = "ts_photo_finish_" if natural else "ts_finish_"
        source = st.radio("Visual source", ["AI enhanced", "Calibrated stack"] if natural else ["Calibrated stack", "AI enhanced"], horizontal=True, key=prefix+"source")
        original = views["stack" if source == "Calibrated stack" else "enhanced"]
        is_fits = result.get("report", {}).get("source_type") == "fits"
        left, right = st.columns(2)
        with left:
            balance = st.slider("Neutralize color cast", 0, 100, 10 if natural else (25 if is_fits else 65), key=prefix+"balance") if original.ndim == 3 else 0
            gradient = st.slider("Reduce broad light pollution", 0, 100, 0 if natural or is_fits else 30, key=prefix+"gradient", help="Visual-only. Can suppress real extended nebulae; keep at zero for scientific inspection.")
            noise = st.slider("Gentle noise reduction", 0, 100, 0 if natural else (35 if is_fits else 45), key=prefix+"noise", help="Edge-aware smoothing; faint stars can still be affected.")
        with right:
            contrast = st.slider("Darken sky / contrast", 0.7, 2.4, 1.05 if natural else (1.20 if is_fits else 1.55), 0.05, key=prefix+"contrast")
            exposure = st.slider("Brightness (stops)", -1.0, 1.0, 0.0, 0.1, key=prefix+"exposure")
            saturation = st.slider("Color saturation", 0.0, 1.5, 1.0, 0.05, key=prefix+"saturation") if original.ndim == 3 else 1.0
        try:
            finished = finish_preview(original, balance/100, gradient/100, noise/100, contrast, exposure, saturation)
            a,b = st.columns(2)
            a.image(original, caption="Before visual finish", use_container_width=True)
            b.image(finished, caption="Natural night-sky finish", use_container_width=True)
            encoded = cv2.cvtColor(finished, cv2.COLOR_RGB2BGR) if finished.ndim == 3 else finished
            ok, png = cv2.imencode(".png", encoded)
            if ok:
                st.download_button("Download visual finish PNG", png.tobytes(), "TrueSky_night_sky_visual.png", "image/png", key=prefix+"download")
            st.caption(f"Display-size PNG: {finished.shape[1]} × {finished.shape[0]} px. Use the existing Download results tab for full-resolution products. No foreground wires or other objects are fabricated or removed.")
        except Exception as exc:
            st.warning("Visual finish unavailable; the original results remain available. " + str(exc))
