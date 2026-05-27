"""
cv_utils.py
Shared helpers for the Computer Vision course.
Dependency-light: numpy + matplotlib (+ optional scipy/skimage inside notebooks).

Sample imagery is generated synthetically so notebooks need no external downloads.
"""

import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------- display
def show(img, title=None, ax=None, cmap="gray", vmin=None, vmax=None):
    """Display a single image (grayscale or RGB) with sensible defaults."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    if img.ndim == 2:
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        ax.imshow(np.clip(img, 0, 1) if img.dtype != np.uint8 else img)
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=11)
    return ax


def show_row(images, titles=None, cmap="gray", figsize=None):
    """Display a row of images for side-by-side comparison."""
    n = len(images)
    figsize = figsize or (3.2 * n, 3.2)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    for i, (ax, im) in enumerate(zip(axes, images)):
        t = titles[i] if titles else None
        show(im, title=t, ax=ax, cmap=cmap)
    plt.tight_layout()
    return axes


# ----------------------------------------------------------------------------- synthetic images
def sample_gray(n=128, seed=0):
    """A synthetic grayscale scene: gradients, shapes, edges and texture.
    Returns a float image in [0, 1]. Deterministic given the seed."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    img = 0.35 + 0.25 * (xx / n)                      # smooth horizontal ramp
    # a bright square
    img[n//6:n//2, n//6:n//2] = 0.85
    # a dark disk
    cy, cx, r = int(0.68 * n), int(0.68 * n), n // 6
    img[(yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2] = 0.15
    # a thin diagonal line (a strong edge)
    for t in range(n):
        j = int(0.15 * n + 0.5 * t)
        if 0 <= j < n:
            img[t, j] = 0.95
    # a patch of fine texture
    img[n//12:n//4, int(0.6*n):int(0.85*n)] += 0.15 * rng.standard_normal((n//4 - n//12, int(0.85*n) - int(0.6*n)))
    return np.clip(img, 0, 1)


def sample_rgb(n=128, seed=0):
    """A synthetic RGB scene with three colored regions over a gradient."""
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    img = np.zeros((n, n, 3))
    img[..., 0] = 0.2 + 0.6 * (xx / n)               # red ramp
    img[..., 1] = 0.2 + 0.6 * (yy / n)               # green ramp
    img[..., 2] = 0.5
    img[n//6:n//2, n//6:n//2] = [0.9, 0.2, 0.2]      # red square
    cy, cx, r = int(0.68 * n), int(0.35 * n), n // 7
    img[(yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2] = [0.2, 0.4, 0.9]   # blue disk
    return np.clip(img, 0, 1)


def checkerboard(n=128, squares=8):
    """A clean checkerboard — ideal for corner and edge demos."""
    s = n // squares
    board = (np.indices((n, n)) // s).sum(axis=0) % 2
    return board.astype(float)


def to_gray(rgb):
    """Luminance conversion (Rec. 601 weights)."""
    return rgb @ np.array([0.299, 0.587, 0.114])


# ----------------------------------------------------------------------------- verification
def check(name, mine, reference, atol=1e-6):
    """Pretty-print a comparison between a from-scratch result and a reference."""
    mine = np.asarray(mine, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if mine.shape != reference.shape:
        print(f"[FAIL] {name:<34} shape {mine.shape} vs {reference.shape}")
        return False
    ok = np.allclose(mine, reference, atol=atol)
    err = float(np.max(np.abs(mine - reference)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name:<34} max|Δ| = {err:.2e}")
    return ok
