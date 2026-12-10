"""
Two-Layer Diffractive Optical Neural Network (ODNN) OAM Mode Sorter — Evaluation Script
=======================================================================================

Evaluates a trained ODNN OAM sorter checkpoint (`final.pt`, produced by
`train_odnn_oam_sorter.py`) on OAM l = +1, l = -1, and composite superposition
beams, optionally under atmospheric turbulence and lateral layer misalignment.

Usage
-----
    python eval_odnn_oam_sorter.py

Prerequisites & Input Files
---------------------------
1. Trained checkpoint (`EvalCfg.model_path`):
   Point `EvalCfg.model_path` to the `final.pt` file saved by the training script
   (default: `runs/ODNN_output/final.pt`). Simulation grid dimensions (`H`, `W`),
   pixel pitch, wavelength, and layer spacings are loaded automatically from `final.pt`.

2. Optional turbulence phase screen (`EvalCfg.turb_folder`, `EvalCfg.w0_over_r0`):
   - Set `w0_over_r0 = 0.0` to evaluate an undisturbed (turbulence-free) beam.
   - For `w0_over_r0 > 0`, the script looks for:
         `<turb_folder>/Turbulence_w0r0_<w0_over_r0:.2f>.mat`
     If found, the 2D phase screen (in radians) is multiplied onto the initial
     Gaussian-vortex field at the beam waist (z = 0) prior to free-space propagation
     to Layer 1. If the file does not exist, a warning is printed and a flat phase
     is used instead.
   - IMPORTANT: The phase screen stored in the `.mat` file MUST match the exact
     simulation grid dimensions `(H, W)` stored in `final.pt` (e.g., `1400 x 1400`);
     otherwise a `ValueError` is raised.

Key Tunable Parameters (see `EvalCfg` class)
--------------------------------------------
- Paths: `model_path`, `turb_folder`, `out_dir`
- Turbulence: `w0_over_r0`
- Optical setup: `w0`, `z0`, `dx_fac`, `det_radius_m`
- Optional lateral misalignment: `test_jitter_layer` (0 = Layer 1, 1 = Layer 2),
  `jitter_dx_mm`, `jitter_dy_mm` (applied with zero-padding, no wrap-around)
- Zoomed detector views: `zoom_radius_mult`, `zoom_normalize`, `zoom_amp_cmap`, `zoom_int_cmap`

Outputs (saved inside `EvalCfg.out_dir`)
----------------------------------------
- `LoadedPhase_Layer{1..N}.{npy, _hsv.png}` : Trained phase masks extracted from `final.pt`.
- `Turbulence_Phase_w0r0_<val>_gray.png` : Applied turbulence phase screen.
- `0_InitialWaist_*`, `1_IncidentOnL1_*`, `2_AfterLayer{1..N}_*`, `3_FinalOutput_*` :
  Amplitude (`cmr.lavender`), intensity (`cmr.lavender`), and phase (`hsv`) maps at
  each plane of the optical system.
- `3_FinalOutput_*_zoom_{D1,D2}_{amplitude,intensity,phase_hsv}.png` :
  Magnified views centered on each beam's target detector aperture(s).
- `fractional_matrix_w0r0_<val>.{png, npy}` & `fractional_matrix_single_modes_*.{png, npy}` :
  Fractional power coupling matrices (3x2 full and 2x2 single-mode).
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fft import fft2, ifft2, fftfreq, fftshift, ifftshift

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import cmasher as cmr
import seaborn as sns

# -----------------------------
# Global dtype, device & plot policy
# -----------------------------
plt.rcParams.update({"font.size": 16})

DTYPE = torch.float32
CDTYPE = torch.complex64
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(DTYPE)


# ============================================================
# 1. Optical Propagation & Field Helpers
# ============================================================
def _rect_filter(u: torch.Tensor, u_lim: torch.Tensor) -> torch.Tensor:
    """Rectangular low-pass mask for band-limited angular spectrum transfer functions."""
    mask = torch.ones_like(u, device=u.device)
    mask[u > (u_lim / 2)] = 0
    mask[u < (-u_lim / 2)] = 0
    return mask


def angular_spectrum_propagation(
    input_field: torch.Tensor,
    propagation_distance: float,
    wavelength: float,
    pixel_size: float,
    padding: bool = True,
    band_limited: bool = True,
) -> torch.Tensor:
    """Propagates a 2D [H, W] or batched 3D [B, H, W] complex field over `propagation_distance`."""
    batch_mode = input_field.dim() == 3
    H, W = input_field.shape[-2:]
    field = input_field

    if padding:
        pad_h = round(2 * H // 2)
        pad_w = round(2 * W // 2)
        field = F.pad(field, [pad_w, pad_w, pad_h, pad_h], value=0.0)

    k = 2 * torch.pi / torch.tensor(wavelength, device=DEVICE, dtype=DTYPE)
    u = fftfreq(field.shape[-2], d=pixel_size).to(DEVICE)
    v = fftfreq(field.shape[-1], d=pixel_size).to(DEVICE)
    uu, vv = torch.meshgrid(u, v, indexing="ij")

    gamma = torch.clamp(1 - (wavelength * uu) ** 2 - (wavelength * vv) ** 2, min=0.0)
    Htf = torch.exp(1j * k * propagation_distance * torch.sqrt(gamma))

    if band_limited:
        du = u[1] - u[0]
        dv = v[1] - v[0]
        u_lim = 1 / (torch.sqrt((2 * du * propagation_distance) ** 2 + 1) * wavelength)
        v_lim = 1 / (torch.sqrt((2 * dv * propagation_distance) ** 2 + 1) * wavelength)
        Htf = Htf * _rect_filter(uu, 2 * u_lim) * _rect_filter(vv, 2 * v_lim)

    if batch_mode:
        Htf = Htf.unsqueeze(0)

    AS = fft2(fftshift(field, dim=(-2, -1)))
    out = ifftshift(ifft2(AS * Htf), dim=(-2, -1))

    if padding:
        out = out[..., pad_h:-pad_h, pad_w:-pad_w]

    return out


def shift_field_zero_pad(field: torch.Tensor, shift_y_px: int, shift_x_px: int) -> torch.Tensor:
    """Spatially shifts a 2D or 3D complex tensor along dims (-2, -1) with zero-padding."""
    if shift_y_px == 0 and shift_x_px == 0:
        return field

    H, W = field.shape[-2], field.shape[-1]
    out = torch.zeros_like(field)

    if abs(shift_y_px) >= H or abs(shift_x_px) >= W:
        return out

    if shift_y_px >= 0:
        src_y, dst_y = slice(0, H - shift_y_px), slice(shift_y_px, H)
    else:
        src_y, dst_y = slice(-shift_y_px, H), slice(0, H + shift_y_px)

    if shift_x_px >= 0:
        src_x, dst_x = slice(0, W - shift_x_px), slice(shift_x_px, W)
    else:
        src_x, dst_x = slice(-shift_x_px, W), slice(0, W + shift_x_px)

    out[..., dst_y, dst_x] = field[..., src_y, src_x]
    return out


def generate_gaussian_vortex_modes(
    modes: List[Tuple[int, int, float]],
    w0: float,
    wavelength: float,
    z: float,
    pixel_num_x: int,
    pixel_num_y: int,
    pixel_size_x: float,
    pixel_size_y: float,
    turb_phasor: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates a Gaussian beam imprinted with a phase-only OAM vortex mask (single mode
    or composite superposition), applies an optional turbulence screen at the waist,
    propagates to Layer 1, and normalizes total propagated energy to 1.0.
    """
    x = torch.linspace(-pixel_num_x // 2, pixel_num_x // 2 - 1, pixel_num_x, device=DEVICE, dtype=DTYPE) * pixel_size_x
    y = torch.linspace(-pixel_num_y // 2, pixel_num_y // 2 - 1, pixel_num_y, device=DEVICE, dtype=DTYPE) * pixel_size_y
    X, Y = torch.meshgrid(x, y, indexing="ij")
    r = torch.sqrt(X ** 2 + Y ** 2)
    phi = torch.atan2(X, Y)

    gaussian_envelope = math.sqrt(2 / math.pi) * (1 / w0) * torch.exp(-(r ** 2) / (w0 ** 2))

    # Build combined phase-only OAM mask: exp(-i * arg(sum(amp * exp(i * l * phi))))
    complex_phase_sum = torch.zeros((pixel_num_x, pixel_num_y), dtype=CDTYPE, device=DEVICE)
    for mode in modes:
        _, l = mode[:2]
        amp = 1.0 if len(mode) == 2 else float(mode[2])
        complex_phase_sum += amp * torch.exp(1j * l * phi)

    field_at_waist = gaussian_envelope * torch.exp(-1j * torch.angle(complex_phase_sum))

    # Apply turbulence phase screen at the waist prior to propagation
    if turb_phasor is not None:
        field_at_waist = field_at_waist * turb_phasor

    if z != 0:
        field_propagated = angular_spectrum_propagation(
            field_at_waist, z, wavelength, pixel_size_x, padding=True, band_limited=True
        )
    else:
        field_propagated = field_at_waist

    # Normalize propagated beam energy to 1.0 for direct fractional-power evaluation
    total_energy = torch.sum(torch.abs(field_propagated) ** 2) * (pixel_size_x * pixel_size_y)
    norm_factor = torch.sqrt(total_energy)

    return field_propagated / norm_factor, field_at_waist / norm_factor


# ============================================================
# 2. Evaluation Model
# ============================================================
class EvalPhasePlates(nn.Module):
    """Inference wrapper for trained diffractive phase plates loaded from `final.pt`."""

    def __init__(self, layer_zs: List[float], to_sensor_z: float, wavelength: float, pixel_size: float, image_size: int):
        super().__init__()
        self.layer_zs = list(layer_zs)
        self.to_sensor_z = float(to_sensor_z)
        self.wavelength = float(wavelength)
        self.pixel_size = float(pixel_size)
        self.image_size = int(image_size)
        self.theta = nn.Parameter(
            torch.empty(len(self.layer_zs), self.image_size, self.image_size, dtype=DTYPE)
        )

    def _phase_from_theta(self) -> torch.Tensor:
        return 2 * math.pi * torch.sigmoid(self.theta)

    def forward(
        self,
        input_field: torch.Tensor,
        force_jitter_layer: int = -1,
        jitter_dx_mm: float = 0.0,
        jitter_dy_mm: float = 0.0,
        return_intermediates: bool = True,
    ):
        batched = input_field.dim() == 3
        field = input_field if batched else input_field.unsqueeze(0)
        phases = self._phase_from_theta()

        shift_x_px = int(round(jitter_dx_mm * 1e-3 / self.pixel_size))
        shift_y_px = int(round(jitter_dy_mm * 1e-3 / self.pixel_size))

        intermediate_fields = []

        for li in range(len(self.layer_zs)):
            if li == force_jitter_layer and (shift_x_px != 0 or shift_y_px != 0):
                field = shift_field_zero_pad(field, shift_y_px=shift_y_px, shift_x_px=shift_x_px)

            field = field * torch.exp(1j * phases[li].unsqueeze(0))

            if return_intermediates:
                intermediate_fields.append(field.clone())

            if li < len(self.layer_zs) - 1:
                field = angular_spectrum_propagation(
                    field, self.layer_zs[li], self.wavelength, self.pixel_size, padding=True, band_limited=True
                )

        field = angular_spectrum_propagation(
            field, self.to_sensor_z, self.wavelength, self.pixel_size, padding=True, band_limited=True
        )
        intensity = (field.abs() ** 2).real

        if not batched:
            intensity = intensity.squeeze(0)
            field = field.squeeze(0)
            if return_intermediates:
                intermediate_fields = [f.squeeze(0) for f in intermediate_fields]

        if return_intermediates:
            return intensity, field, intermediate_fields

        return intensity


# ============================================================
# 3. Turbulence Loader & Detector Masks
# ============================================================
def load_turbulence_phasor(w0_over_r0: float, folder_path: str, H: int, W: int) -> torch.Tensor:
    """
    Loads a 2D Kolmogorov phase screen (radians) from `<folder_path>/Turbulence_w0r0_<val:.2f>.mat`
    and returns exp(1j * phase). Falls back to a flat phase if `w0_over_r0 == 0` or the file is
    not found. Raises ValueError if the `.mat` array does not match the simulation grid `(H, W)`.
    """
    if w0_over_r0 <= 1e-6:
        return torch.ones((H, W), dtype=CDTYPE, device=DEVICE)

    mat_path = os.path.join(folder_path, f"Turbulence_w0r0_{w0_over_r0:.2f}.mat")
    if not os.path.exists(mat_path):
        print(f"Warning: Turbulence file not found at '{mat_path}'. Proceeding with flat phase (no turbulence).")
        return torch.ones((H, W), dtype=CDTYPE, device=DEVICE)

    mat_data = sio.loadmat(mat_path)
    phase_rad = None
    for key, val in mat_data.items():
        if not key.startswith("__"):
            phase_rad = val
            break

    if phase_rad is None:
        raise ValueError(f"No valid phase array found in '{mat_path}'.")

    phase_rad = np.array(phase_rad, dtype=np.float32)
    if phase_rad.shape != (H, W):
        raise ValueError(
            f"Turbulence screen shape {phase_rad.shape} in '{mat_path}' does not match "
            f"simulation grid ({H}, {W}) loaded from checkpoint."
        )

    return torch.exp(1j * torch.tensor(phase_rad, dtype=DTYPE, device=DEVICE))


def get_circular_detector_masks(
    H: int, W: int, centers: Dict[str, Tuple[float, float]], radius_px: float
) -> Dict[str, torch.Tensor]:
    yy, xx = torch.meshgrid(torch.arange(H, device=DEVICE), torch.arange(W, device=DEVICE), indexing="ij")
    return {
        name: torch.where((xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2, 1.0, 0.0)
        for name, (cx, cy) in centers.items()
    }


# ============================================================
# 4. Plotting Helpers
# ============================================================
def _save_imshow(
    arr: np.ndarray,
    cmap,
    out_path: str,
    pixel_size: float,
    vmin=None,
    vmax=None,
    centers: Optional[Dict[str, Tuple[float, float]]] = None,
    radius: Optional[float] = None,
    ticks=None,
    ticklabels=None,
    cbar_label: Optional[str] = None,
):
    H, W = arr.shape
    half_w_mm = (W * pixel_size) / 2 * 1e3
    half_h_mm = (H * pixel_size) / 2 * 1e3
    extent = [-half_w_mm, half_w_mm, -half_h_mm, half_h_mm]

    plt.figure(figsize=(7, 6), dpi=160)
    ax = plt.gca()
    im = plt.imshow(arr, cmap=cmap, origin="lower", vmin=vmin, vmax=vmax, extent=extent)

    if centers is not None and radius is not None:
        r_mm = radius * pixel_size * 1e3
        for _, (cx_px, cy_px) in centers.items():
            cx_mm = (cx_px - (W - 1) / 2) * pixel_size * 1e3
            cy_mm = (cy_px - (H - 1) / 2) * pixel_size * 1e3
            circle = plt.Circle(
                (cx_mm, cy_mm), r_mm, color="white", fill=False, linestyle="--", linewidth=1.5, alpha=0.8
            )
            ax.add_patch(circle)

    cbar = plt.colorbar(im)
    if ticks is not None:
        cbar.set_ticks(ticks)
    if ticklabels is not None:
        cbar.set_ticklabels(ticklabels)
    if cbar_label is not None:
        cbar.set_label(cbar_label, fontsize=26, labelpad=10)

    plt.xlabel("x (mm)", fontsize=24, labelpad=8)
    plt.ylabel("y (mm)", fontsize=24, labelpad=8)
    ax.tick_params(axis="both", which="major", labelsize=20, width=1.8, length=7, pad=6)
    if half_h_mm >= 1.0:
        plt.yticks([-1.0, 0.0, 1.0])
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def save_complex_field_plots(
    field: torch.Tensor,
    out_prefix: str,
    pixel_size: float,
    centers=None,
    radius=None,
):
    f_cpu = field.detach().to("cpu")
    amp = torch.abs(f_cpu).numpy()
    phs = torch.angle(f_cpu).numpy()
    _save_imshow(amp, cmap=cmr.lavender, out_path=f"{out_prefix}_amplitude_lavender.png",
                 pixel_size=pixel_size, centers=centers, radius=radius)
    _save_imshow(phs, cmap="hsv", out_path=f"{out_prefix}_phase_hsv.png",
                 pixel_size=pixel_size, vmin=-np.pi, vmax=np.pi, centers=centers, radius=radius)


def save_intensity_plot(
    intensity: torch.Tensor,
    out_path: str,
    pixel_size: float,
    centers=None,
    radius=None,
):
    img = intensity.detach().to("cpu").numpy()
    _save_imshow(img, cmap=cmr.lavender, out_path=out_path, pixel_size=pixel_size, centers=centers, radius=radius)


def save_phase_mask_plot(mask_radians: torch.Tensor, out_path: str, pixel_size: float):
    m = mask_radians.detach().to("cpu").numpy()
    _save_imshow(
        m,
        cmap="hsv",
        out_path=out_path,
        pixel_size=pixel_size,
        vmin=0.0,
        vmax=2 * math.pi,
        ticks=[0, np.pi, 2 * np.pi],
        ticklabels=[r"$0$", r"$\pi$", r"$2\pi$"],
        cbar_label="Phase response (rad)",
    )


def save_zoomed_detector_plot(
    arr: np.ndarray,
    cmap,
    out_path: str,
    center_px: Tuple[float, float],
    radius_px: float,
    pixel_size: float,
    zoom_radius_mult: float = 1.8,
    cbar_label: str = "",
    normalize: bool = False,
    is_phase: bool = False,
    dpi: int = 300,
):
    """Saves a square magnified view centered on a single detector aperture."""
    H, W = arr.shape
    px_mm = pixel_size * 1e3
    extent = [-(W * px_mm) / 2.0, (W * px_mm) / 2.0, -(H * px_mm) / 2.0, (H * px_mm) / 2.0]

    cx_px, cy_px = center_px
    cx_mm = (cx_px - (W - 1) / 2.0) * px_mm
    cy_mm = (cy_px - (H - 1) / 2.0) * px_mm
    r_mm = radius_px * px_mm
    half_mm = zoom_radius_mult * r_mm

    if is_phase:
        plot_arr = arr
        vmin, vmax = -np.pi, np.pi
    elif normalize:
        plot_arr = arr / (arr.max() + 1e-12)
        vmin, vmax = 0.0, 1.0
    else:
        plot_arr = arr
        vmin, vmax = 0.0, float(arr.max())

    fig, ax = plt.subplots(figsize=(7, 6), dpi=dpi)
    cmap_obj = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    ax.set_facecolor("black" if is_phase else cmap_obj(0.0))

    im = ax.imshow(plot_arr, cmap=cmap_obj, origin="lower", vmin=vmin, vmax=vmax, extent=extent)

    circle = plt.Circle(
        (cx_mm, cy_mm), r_mm, color="white", fill=False, linestyle="--", linewidth=2.2, alpha=0.9
    )
    ax.add_patch(circle)

    ax.set_xlim(cx_mm - half_mm, cx_mm + half_mm)
    ax.set_ylim(cy_mm - half_mm, cy_mm + half_mm)
    ax.set_aspect("equal")

    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.05)
    if is_phase:
        cbar.set_ticks([-np.pi, 0.0, np.pi])
        cbar.set_ticklabels([r"$-\pi$", r"$0$", r"$\pi$"])
    elif normalize:
        cbar.set_ticks([0.0, 0.5, 1.0])
    if cbar_label:
        cbar.set_label(cbar_label, fontsize=20, labelpad=10)
    cbar.ax.tick_params(labelsize=18, width=1.6, length=6)

    ax.set_xlabel("x (mm)", fontsize=22, labelpad=8)
    ax.set_ylabel("y (mm)", fontsize=22, labelpad=8)
    ax.tick_params(axis="both", which="major", labelsize=20, width=1.8, length=7, pad=6)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_zoomed_output_plots(
    final_field: torch.Tensor,
    intensity_out: torch.Tensor,
    out_prefix: str,
    target_detectors: List[Tuple[str, Tuple[float, float]]],
    radius_px: float,
    pixel_size: float,
    zoom_radius_mult: float = 1.8,
    amp_cmap=cmr.lavender,
    int_cmap=cmr.lavender,
    phase_cmap: str = "hsv",
    normalize: bool = False,
):
    """Saves zoomed-in amplitude, intensity, and phase plots around each target detector."""
    f_cpu = final_field.detach().to("cpu")
    amp_np = torch.abs(f_cpu).numpy()
    phs_np = torch.angle(f_cpu).numpy()
    int_np = intensity_out.detach().to("cpu").numpy()

    amp_label = "Normalized Amplitude (a.u.)" if normalize else "Amplitude (a.u.)"
    int_label = "Normalized Intensity (a.u.)" if normalize else "Intensity (a.u.)"

    for det_label, center_px in target_detectors:
        save_zoomed_detector_plot(
            arr=amp_np, cmap=amp_cmap,
            out_path=f"{out_prefix}_zoom_{det_label}_amplitude.png",
            center_px=center_px, radius_px=radius_px, pixel_size=pixel_size,
            zoom_radius_mult=zoom_radius_mult, cbar_label=amp_label, normalize=normalize,
        )
        save_zoomed_detector_plot(
            arr=int_np, cmap=int_cmap,
            out_path=f"{out_prefix}_zoom_{det_label}_intensity.png",
            center_px=center_px, radius_px=radius_px, pixel_size=pixel_size,
            zoom_radius_mult=zoom_radius_mult, cbar_label=int_label, normalize=normalize,
        )
        save_zoomed_detector_plot(
            arr=phs_np, cmap=phase_cmap,
            out_path=f"{out_prefix}_zoom_{det_label}_phase_hsv.png",
            center_px=center_px, radius_px=radius_px, pixel_size=pixel_size,
            zoom_radius_mult=zoom_radius_mult, cbar_label="Phase (rad)",
            normalize=False, is_phase=True,
        )


def plot_power_matrix(
    cm: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
    title: str,
    out_path: str,
    tick_fontsize: int = 28,
    label_fontsize: int = 30,
    annot_fontsize: int = 22,
    title_fontsize: int = 20,
    cbar_fontsize: int = 24,
):
    """Plots and saves a fractional power-coupling heatmap."""
    fig, ax = plt.subplots(figsize=(7, 6), dpi=160)
    sns.heatmap(
        cm,
        ax=ax,
        annot=True,
        fmt=".1%",
        cmap="Blues",
        xticklabels=col_labels,
        yticklabels=row_labels,
        annot_kws={"size": annot_fontsize},
    )

    ax.tick_params(axis="x", labelsize=tick_fontsize, rotation=0)
    ax.tick_params(axis="y", labelsize=tick_fontsize, rotation=90)

    if ax.collections and ax.collections[0].colorbar is not None:
        ax.collections[0].colorbar.ax.tick_params(labelsize=cbar_fontsize)

    ax.set_ylabel("Input Beam", fontsize=label_fontsize, labelpad=8)
    ax.set_xlabel("Output Detector", fontsize=label_fontsize, labelpad=8)
    ax.set_title(title, fontsize=title_fontsize, pad=12)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 5. Configuration & Main Evaluation Routine
# ============================================================
class EvalCfg:
    # Paths (point `model_path` to `final.pt` generated by `train_odnn_oam_sorter.py`)
    model_path: str = "runs/ODNN_output/final.pt"
    turb_folder: str = "Turbulence Phases"
    out_dir: str = "eval_results/odnn_eval"

    # Turbulence strength w0/r0 (0.00 = undisturbed beam; >0 loads matching .mat screen)
    w0_over_r0: float = 0.00

    # Incident beam & detector geometry
    w0: float = 0.5e-3          # Beam waist radius at z = 0 (m)
    z0: float = 0.5             # Propagation distance from waist to Layer 1 (m)
    dx_fac: float = 2.7         # Horizontal detector offset factor (dx = W // dx_fac)
    det_radius_m: float = 150e-6  # Circular detector aperture radius (m)

    # Optional lateral layer misalignment (0 = Layer 1, 1 = Layer 2; set shifts to 0.0 for aligned)
    test_jitter_layer: int = 0
    jitter_dx_mm: float = 0.0
    jitter_dy_mm: float = 0.0

    # Zoomed detector plot settings
    zoom_radius_mult: float = 1.8  # Half-width of zoom window in units of detector radius
    zoom_normalize: bool = False   # If True, normalizes zoomed amplitude & intensity to [0, 1]
    zoom_amp_cmap = cmr.lavender
    zoom_int_cmap = cmr.lavender


def main():
    cfg = EvalCfg()

    if not os.path.exists(cfg.model_path):
        raise FileNotFoundError(
            f"Checkpoint not found at '{cfg.model_path}'. "
            "Run `train_odnn_oam_sorter.py` first or update `EvalCfg.model_path`."
        )

    os.makedirs(cfg.out_dir, exist_ok=True)

    checkpoint = torch.load(cfg.model_path, map_location=DEVICE, weights_only=False)
    m_cfg = checkpoint["cfg"]
    H, W = m_cfg["H"], m_cfg["W"]
    pixel_size = m_cfg["pixel_size"]
    pixel_area = pixel_size ** 2
    wavelength = m_cfg["wavelength"]

    print(
        f"Loaded '{cfg.model_path}' | Grid: {H}x{W}, pixel_size={pixel_size:.2e} m, "
        f"layer_zs={m_cfg['layer_zs']}, to_sensor_z={m_cfg['to_sensor_z']}"
    )

    model = EvalPhasePlates(
        layer_zs=m_cfg["layer_zs"],
        to_sensor_z=m_cfg["to_sensor_z"],
        wavelength=wavelength,
        pixel_size=pixel_size,
        image_size=H,
    ).to(DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    # Save trained phase masks extracted from `final.pt`
    with torch.no_grad():
        loaded_phases = model._phase_from_theta()
        for li, phase_mask in enumerate(loaded_phases):
            np.save(os.path.join(cfg.out_dir, f"LoadedPhase_Layer{li + 1}.npy"), phase_mask.cpu().numpy())
            save_phase_mask_plot(
                phase_mask,
                out_path=os.path.join(cfg.out_dir, f"LoadedPhase_Layer{li + 1}_hsv.png"),
                pixel_size=pixel_size,
            )
    print(f"[+] Saved {len(loaded_phases)} phase masks to '{cfg.out_dir}'.")

    # Load optional turbulence screen (must match grid size H x W)
    print(f"\nLoading turbulence (w0/r0 = {cfg.w0_over_r0:.2f})...")
    turb_phasor = load_turbulence_phasor(cfg.w0_over_r0, cfg.turb_folder, H, W)
    _save_imshow(
        torch.angle(turb_phasor).cpu().numpy(),
        cmap="gray",
        out_path=os.path.join(cfg.out_dir, f"Turbulence_Phase_w0r0_{cfg.w0_over_r0:.2f}_gray.png"),
        pixel_size=pixel_size,
        vmin=-np.pi,
        vmax=np.pi,
    )

    # Beam definitions and detector layout
    beam_configs = {
        "m=+1": [(0, 1, 1.0)],
        "m=-1": [(0, -1, 1.0)],
        "Composite": [(0, -1, 1.0), (0, 1, 1.0)],
    }

    cx_mid, cy_mid = (W - 1) / 2, (H - 1) / 2
    dx = W // cfg.dx_fac
    centers = {
        "D1": (cx_mid + dx, cy_mid),  # Target detector for l = +1
        "D2": (cx_mid - dx, cy_mid),  # Target detector for l = -1
    }
    beam_target_detectors = {
        "m=+1": [("D1", centers["D1"])],
        "m=-1": [("D2", centers["D2"])],
        "Composite": [("D1", centers["D1"]), ("D2", centers["D2"])],
    }

    det_radius_px = cfg.det_radius_m / pixel_size
    det_masks = get_circular_detector_masks(H, W, centers, radius_px=det_radius_px)
    fraction_matrix = np.zeros((len(beam_configs), 2))

    print(
        f"\n--- Evaluation Results (w0/r0 = {cfg.w0_over_r0:.2f} | "
        f"Jitter: Layer {cfg.test_jitter_layer + 1}, dX={cfg.jitter_dx_mm} mm, dY={cfg.jitter_dy_mm} mm) ---"
    )

    for i, (name, modes) in enumerate(beam_configs.items()):
        safe_name = name.replace("=", "").replace("+", "")
        suffix = f"{safe_name}_w0r0_{cfg.w0_over_r0:.2f}"

        incident_field, waist_field = generate_gaussian_vortex_modes(
            modes=modes,
            w0=cfg.w0,
            wavelength=wavelength,
            z=cfg.z0,
            pixel_num_x=H,
            pixel_num_y=W,
            pixel_size_x=pixel_size,
            pixel_size_y=pixel_size,
            turb_phasor=turb_phasor,
        )

        # Save initial waist field (with turbulence applied)
        waist_prefix = os.path.join(cfg.out_dir, f"0_InitialWaist_{suffix}")
        save_complex_field_plots(waist_field, out_prefix=waist_prefix, pixel_size=pixel_size)
        save_intensity_plot((torch.abs(waist_field) ** 2).real, f"{waist_prefix}_intensity_lavender.png", pixel_size)

        # Save incident field arriving at Layer 1
        inc_prefix = os.path.join(cfg.out_dir, f"1_IncidentOnL1_{suffix}")
        save_complex_field_plots(incident_field, out_prefix=inc_prefix, pixel_size=pixel_size)
        save_intensity_plot((torch.abs(incident_field) ** 2).real, f"{inc_prefix}_intensity_lavender.png", pixel_size)

        input_power = torch.sum(torch.abs(incident_field) ** 2).item() * pixel_area

        with torch.no_grad():
            intensity_out, final_field, intermediate_fields = model(
                incident_field,
                force_jitter_layer=cfg.test_jitter_layer,
                jitter_dx_mm=cfg.jitter_dx_mm,
                jitter_dy_mm=cfg.jitter_dy_mm,
                return_intermediates=True,
            )

        # Save intermediate fields directly after each diffractive layer
        for li, layer_field in enumerate(intermediate_fields):
            layer_prefix = os.path.join(cfg.out_dir, f"2_AfterLayer{li + 1}_{suffix}")
            save_complex_field_plots(layer_field, out_prefix=layer_prefix, pixel_size=pixel_size)
            save_intensity_plot((torch.abs(layer_field) ** 2).real, f"{layer_prefix}_intensity_lavender.png", pixel_size)

        # Save full and zoomed-in output plane fields
        out_prefix = os.path.join(cfg.out_dir, f"3_FinalOutput_{suffix}")
        save_complex_field_plots(final_field, out_prefix=out_prefix, pixel_size=pixel_size,
                                 centers=centers, radius=det_radius_px)
        save_intensity_plot(intensity_out, f"{out_prefix}_intensity_lavender.png", pixel_size,
                            centers=centers, radius=det_radius_px)

        save_zoomed_output_plots(
            final_field=final_field,
            intensity_out=intensity_out,
            out_prefix=out_prefix,
            target_detectors=beam_target_detectors[name],
            radius_px=det_radius_px,
            pixel_size=pixel_size,
            zoom_radius_mult=cfg.zoom_radius_mult,
            amp_cmap=cfg.zoom_amp_cmap,
            int_cmap=cfg.zoom_int_cmap,
            normalize=cfg.zoom_normalize,
        )

        # Fractional power coupled into circular detector apertures
        frac_d1 = (torch.sum(intensity_out * det_masks["D1"]).item() * pixel_area) / input_power
        frac_d2 = (torch.sum(intensity_out * det_masks["D2"]).item() * pixel_area) / input_power

        fraction_matrix[i, 0] = frac_d1
        fraction_matrix[i, 1] = frac_d2

        print(f"  {name:10s} -> D1: {frac_d1:5.1%} | D2: {frac_d2:5.1%}")

    # Save full (3x2) and single-mode (2x2) fractional power matrices
    latex_beam_names = [r"$\ell_1 = +1$", r"$\ell_2 = -1$", r"Composite"]
    latex_det_names = [r"D1", r"D2"]
    title = fr"$w_0/r_0={cfg.w0_over_r0:.2f}$"

    plot_power_matrix(
        cm=fraction_matrix,
        row_labels=latex_beam_names,
        col_labels=latex_det_names,
        title=title,
        out_path=os.path.join(cfg.out_dir, f"fractional_matrix_w0r0_{cfg.w0_over_r0:.2f}.png"),
    )
    np.save(os.path.join(cfg.out_dir, f"fractional_matrix_w0r0_{cfg.w0_over_r0:.2f}.npy"), fraction_matrix)

    single_mode_matrix = fraction_matrix[:2, :]
    plot_power_matrix(
        cm=single_mode_matrix,
        row_labels=latex_beam_names[:2],
        col_labels=latex_det_names,
        title=title,
        out_path=os.path.join(cfg.out_dir, f"fractional_matrix_single_modes_w0r0_{cfg.w0_over_r0:.2f}.png"),
    )
    np.save(
        os.path.join(cfg.out_dir, f"fractional_matrix_single_modes_w0r0_{cfg.w0_over_r0:.2f}.npy"),
        single_mode_matrix,
    )

    print(f"\n[+] Evaluation complete. All plots and matrices saved under '{cfg.out_dir}'.")


if __name__ == "__main__":
    main()