"""
Two-Layer Diffractive Optical Neural Network (ODNN) OAM Mode Sorter — Misalignment Tolerance Sweeps
===================================================================================================

Evaluates the sensitivity of a trained ODNN OAM sorter checkpoint (`final.pt`,
produced by `train_odnn_oam_sorter.py`) to one-at-a-time optical and mechanical
misalignments:
  1. Lateral X/Y shift of each diffractive layer (`sweep_jitter_dx_mm`, `sweep_jitter_dy_mm`)
  2. Axial defocus via waist-to-Layer-1 distance offset (`sweep_dz_mm`)
  3. Input beam angular tilt along X and Y (`sweep_tilt_x_deg`, `sweep_tilt_y_deg`)

Usage
-----
    python sweep_misalignments.py

How to Customize (see `SweepCfg` class)
---------------------------------------
- Checkpoint & output: Set `model_path` to your `final.pt` file (default:
  `runs/ODNN_output/final.pt`) and `out_dir` to the desired results folder.
- Custom sweep values: Edit any `sweep_*` list in `SweepCfg` to test specific
  offsets or angles. Set any sweep list to `[]` (or `test_jitter_layers = []`)
  to skip that sweep.
- Combined turbulence + misalignment: Leave `w0_over_r0 = 0.0` for misalignment-only
  sweeps, or set `w0_over_r0 > 0` with a matching `.mat` file in `turb_folder`.
- Speed vs. field plots: Set `save_example_fields = False` to export only CSV tables
  and tolerance curves; leave `True` to also save full field maps for the baseline
  and the representative offsets listed in `example_values`.

Outputs (saved inside `SweepCfg.out_dir`)
-----------------------------------------
- `sweep_<name>.csv` : Per-point coupling efficiencies (%) and crosstalk (dB) for
  OAM +1 and OAM -1.
- `sweep_<name>_efficiency.png` & `sweep_<name>_crosstalk.png` : 300 DPI tolerance curves.
- `example_fields/` (optional) : Incident, intermediate-layer, and output-plane
  intensity/amplitude (`cmr.lavender`), phase (`hsv`), and fractional power matrix
  plots for the aligned baseline and selected example misalignments.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import csv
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
import cmasher as cmr
import seaborn as sns

# -----------------------------
# Global dtype, device & plot policy
# -----------------------------
DTYPE = torch.float32
CDTYPE = torch.complex64
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(DTYPE)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "axes.linewidth": 1.2,
})


# ============================================================
# 1. Optical Propagation & Field Helpers
# ============================================================
def shift_field_zero_pad(field: torch.Tensor, shift_y_px: int, shift_x_px: int) -> torch.Tensor:
    """
    Spatially shifts a 2D [H, W] or 3D [B, H, W] complex tensor along dims (-2, -1)
    with zero-padding (no circular wrap-around).
    """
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
    """Propagates a 2D or batched 3D complex field using band-limited ASP (3x zero-padding for tilt/defocus)."""
    batch_mode = input_field.dim() == 3
    H, W = input_field.shape[-2:]
    field = input_field

    if padding:
        pad_h = round(3 * H // 2)
        pad_w = round(3 * W // 2)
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
    """Generates a Gaussian-vortex beam, applies optional turbulence at the waist, and propagates by z."""
    x = torch.linspace(-pixel_num_x // 2, pixel_num_x // 2 - 1, pixel_num_x, device=DEVICE, dtype=DTYPE) * pixel_size_x
    y = torch.linspace(-pixel_num_y // 2, pixel_num_y // 2 - 1, pixel_num_y, device=DEVICE, dtype=DTYPE) * pixel_size_y
    X, Y = torch.meshgrid(x, y, indexing="ij")
    r = torch.sqrt(X ** 2 + Y ** 2)
    phi = torch.atan2(X, Y)

    gaussian_envelope = math.sqrt(2 / math.pi) * (1 / w0) * torch.exp(-(r ** 2) / (w0 ** 2))

    complex_phase_sum = torch.zeros((pixel_num_x, pixel_num_y), dtype=CDTYPE, device=DEVICE)
    for mode in modes:
        _, l = mode[:2]
        amp = 1.0 if len(mode) == 2 else float(mode[2])
        complex_phase_sum += amp * torch.exp(1j * l * phi)

    field_at_waist = gaussian_envelope * torch.exp(-1j * torch.angle(complex_phase_sum))

    if turb_phasor is not None:
        field_at_waist = field_at_waist * turb_phasor

    if z != 0:
        field_propagated = angular_spectrum_propagation(
            field_at_waist, z, wavelength, pixel_size_x, padding=True, band_limited=True
        )
    else:
        field_propagated = field_at_waist

    total_energy = torch.sum(torch.abs(field_propagated) ** 2) * (pixel_size_x * pixel_size_y)
    norm_factor = torch.sqrt(total_energy)

    return field_propagated / norm_factor, field_at_waist / norm_factor


# ============================================================
# 2. Evaluation Model
# ============================================================
class EvalPhasePlates(nn.Module):
    """Inference wrapper for trained phase plates with optional per-layer lateral shift."""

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
        return_intermediates: bool = False,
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
    """Loads an optional `.mat` turbulence screen (rad) matching grid `(H, W)`, or flat phase if `w0_over_r0 == 0`."""
    if w0_over_r0 <= 1e-6:
        return torch.ones((H, W), dtype=CDTYPE, device=DEVICE)

    mat_path = os.path.join(folder_path, f"Turbulence_w0r0_{w0_over_r0:.2f}.mat")
    if not os.path.exists(mat_path):
        print(f"Warning: Turbulence file not found at '{mat_path}'. Proceeding with flat phase.")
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
        raise ValueError(f"Turbulence screen shape {phase_rad.shape} does not match grid ({H}, {W}).")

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
# 4. Plotting & CSV Export Helpers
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
    cbar_label: str = "",
    is_phase: bool = False,
    dpi: int = 300,
):
    H, W = arr.shape
    half_w_mm = (W * pixel_size) / 2 * 1e3
    half_h_mm = (H * pixel_size) / 2 * 1e3
    extent = [-half_w_mm, half_w_mm, -half_h_mm, half_h_mm]

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=dpi)
    im = ax.imshow(arr, cmap=cmap, origin="lower", vmin=vmin, vmax=vmax, extent=extent)

    if centers is not None and radius is not None:
        r_mm = radius * pixel_size * 1e3
        for _, (cx_px, cy_px) in centers.items():
            cx_mm = (cx_px - (W - 1) / 2) * pixel_size * 1e3
            cy_mm = (cy_px - (H - 1) / 2) * pixel_size * 1e3
            circle = plt.Circle(
                (cx_mm, cy_mm), r_mm, color="white", fill=False, linestyle="--", linewidth=2.0, alpha=0.9
            )
            ax.add_patch(circle)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if is_phase:
        cbar.set_ticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
        cbar.set_ticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    if cbar_label:
        cbar.set_label(cbar_label, fontsize=15, labelpad=8)
    cbar.ax.tick_params(labelsize=13)

    ax.set_xlabel("x (mm)", fontsize=16)
    ax.set_ylabel("y (mm)", fontsize=16)
    ax.tick_params(axis="both", which="major", labelsize=14, width=1.2, length=5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_complex_field_plots(
    field: torch.Tensor,
    out_prefix: str,
    pixel_size: float,
    centers=None,
    radius=None,
    normalize: bool = True,
    save_intensity_npy: bool = False,
):
    f_cpu = field.detach().to("cpu")
    amp = torch.abs(f_cpu).numpy()
    intensity = amp ** 2
    phs = torch.angle(f_cpu).numpy()

    if normalize:
        int_plot = intensity / (intensity.max() + 1e-12)
        amp_plot = amp / (amp.max() + 1e-12)
        vmin_mag, vmax_mag = 0.0, 1.0
        int_label = "Normalized Intensity (a.u.)"
        amp_label = "Normalized Amplitude (a.u.)"
    else:
        int_plot, amp_plot = intensity, amp
        vmin_mag, vmax_mag = None, None
        int_label = "Intensity (a.u.)"
        amp_label = "Amplitude (a.u.)"

    _save_imshow(int_plot, cmap=cmr.lavender, out_path=f"{out_prefix}_intensity_lavender.png",
                 pixel_size=pixel_size, vmin=vmin_mag, vmax=vmax_mag,
                 centers=centers, radius=radius, cbar_label=int_label)
    _save_imshow(amp_plot, cmap=cmr.lavender, out_path=f"{out_prefix}_amplitude_lavender.png",
                 pixel_size=pixel_size, vmin=vmin_mag, vmax=vmax_mag,
                 centers=centers, radius=radius, cbar_label=amp_label)
    _save_imshow(phs, cmap="hsv", out_path=f"{out_prefix}_phase_hsv.png",
                 pixel_size=pixel_size, vmin=-np.pi, vmax=np.pi,
                 centers=centers, radius=radius, cbar_label="Phase (rad)", is_phase=True)

    if save_intensity_npy:
        np.save(f"{out_prefix}_intensity.npy", intensity)


def plot_power_matrix(cm: np.ndarray, row_labels: List[str], col_labels: List[str],
                      title: str, out_path: str, dpi: int = 300):
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=dpi)
    hm = sns.heatmap(
        cm, annot=True, fmt=".1%", cmap="Blues", vmin=0.0, vmax=0.65,
        xticklabels=col_labels, yticklabels=row_labels,
        annot_kws={"size": 15, "weight": "bold"},
        cbar_kws={"label": "Fractional Power"},
        ax=ax,
    )
    cbar = hm.collections[0].colorbar
    cbar.ax.tick_params(labelsize=13)
    cbar.set_label("Fractional Power", fontsize=15, labelpad=8)

    ax.set_ylabel("OAM Component", fontsize=16)
    ax.set_xlabel("Output Channel", fontsize=16)
    ax.set_title(title, fontsize=16, pad=12)
    ax.tick_params(axis="both", labelsize=14)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_sweep_csv(rows: List[Dict], param_col: str, csv_path: str):
    fieldnames = [
        param_col,
        "plus1_to_D1_pct",
        "plus1_to_D2_pct",
        "minus1_to_D1_pct",
        "minus1_to_D2_pct",
        "xtalk_plus1_dB",
        "xtalk_minus1_dB",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_sweep_line_plots(
    rows: List[Dict],
    param_col: str,
    xlabel: str,
    title_prefix: str,
    out_dir: str,
    sweep_name: str,
    dpi: int = 300,
):
    x_vals = [r[param_col] for r in rows]
    p1_d1 = [r["plus1_to_D1_pct"] for r in rows]
    p1_d2 = [r["plus1_to_D2_pct"] for r in rows]
    m1_d1 = [r["minus1_to_D1_pct"] for r in rows]
    m1_d2 = [r["minus1_to_D2_pct"] for r in rows]
    xt_p1 = [r["xtalk_plus1_dB"] for r in rows]
    xt_m1 = [r["xtalk_minus1_dB"] for r in rows]

    c_plus = "#5e3c99"
    c_minus = "#1b7837"

    # Efficiency (%) vs parameter
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=dpi)
    ax.plot(x_vals, p1_d1, color=c_plus, marker="o", markersize=7, linewidth=2.2,
            label=r"OAM $+1 \rightarrow$ D1 (Target)")
    ax.plot(x_vals, m1_d2, color=c_minus, marker="s", markersize=7, linewidth=2.2,
            label=r"OAM $-1 \rightarrow$ D2 (Target)")
    ax.plot(x_vals, p1_d2, color=c_plus, marker="o", markersize=6, linewidth=1.8, linestyle="--", alpha=0.75,
            label=r"OAM $+1 \rightarrow$ D2 (Leakage)")
    ax.plot(x_vals, m1_d1, color=c_minus, marker="s", markersize=6, linewidth=1.8, linestyle="--", alpha=0.75,
            label=r"OAM $-1 \rightarrow$ D1 (Leakage)")
    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel("Coupling Efficiency (%)", fontsize=16)
    ax.set_title(f"{title_prefix}: Efficiency", fontsize=16, pad=10)
    ax.tick_params(axis="both", which="major", labelsize=14, width=1.2, length=5)
    ax.grid(True, linestyle=":", linewidth=0.9, alpha=0.7)
    ax.legend(frameon=True, framealpha=0.92, edgecolor="0.8")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{sweep_name}_efficiency.png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # Crosstalk (dB) vs parameter
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=dpi)
    ax.plot(x_vals, xt_p1, color=c_plus, marker="o", markersize=7, linewidth=2.2,
            label=r"OAM $+1$ Crosstalk (D2 / D1)")
    ax.plot(x_vals, xt_m1, color=c_minus, marker="s", markersize=7, linewidth=2.2,
            label=r"OAM $-1$ Crosstalk (D1 / D2)")
    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel("Crosstalk (dB)", fontsize=16)
    ax.set_title(f"{title_prefix}: Crosstalk", fontsize=16, pad=10)
    ax.tick_params(axis="both", which="major", labelsize=14, width=1.2, length=5)
    ax.grid(True, linestyle=":", linewidth=0.9, alpha=0.7)
    ax.legend(frameon=True, framealpha=0.92, edgecolor="0.8")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{sweep_name}_crosstalk.png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 5. Single-Point Evaluation Helper
# ============================================================
def evaluate_point(
    model: EvalPhasePlates,
    fields_dict: Dict[str, torch.Tensor],
    det_masks: Dict[str, torch.Tensor],
    det_names: List[str],
    centers: Dict[str, Tuple[float, float]],
    det_radius_px: float,
    pixel_size: float,
    jitter_layer: int = -1,
    jitter_dx_mm: float = 0.0,
    jitter_dy_mm: float = 0.0,
    save_fields_dir: Optional[str] = None,
    title_suffix: str = "",
    normalize_field_plots: bool = True,
    save_intensity_npy: bool = True,
) -> Dict[str, float]:
    """
    Evaluates OAM +1 and OAM -1 (plus Superposition when saving example fields)
    and returns coupling efficiencies (%) and inter-channel crosstalk (dB).
    """
    pixel_area = pixel_size ** 2
    eps = 1e-12

    modes_to_run = ["OAM_+1", "OAM_-1", "Superposition"] if save_fields_dir is not None else ["OAM_+1", "OAM_-1"]
    fraction_matrix = np.zeros((len(modes_to_run), 2))

    if save_fields_dir is not None:
        os.makedirs(save_fields_dir, exist_ok=True)

    for i, name in enumerate(modes_to_run):
        incident_field = fields_dict[name]
        input_power = torch.sum(torch.abs(incident_field) ** 2).item() * pixel_area

        with torch.no_grad():
            if save_fields_dir is not None:
                intensity_out, final_field, intermediate_fields = model(
                    incident_field,
                    force_jitter_layer=jitter_layer,
                    jitter_dx_mm=jitter_dx_mm,
                    jitter_dy_mm=jitter_dy_mm,
                    return_intermediates=True,
                )
            else:
                intensity_out = model(
                    incident_field,
                    force_jitter_layer=jitter_layer,
                    jitter_dx_mm=jitter_dx_mm,
                    jitter_dy_mm=jitter_dy_mm,
                    return_intermediates=False,
                )
                final_field, intermediate_fields = None, []

        if save_fields_dir is not None:
            save_complex_field_plots(
                incident_field,
                out_prefix=os.path.join(save_fields_dir, f"1_IncidentOnL1_{name}"),
                pixel_size=pixel_size,
                normalize=normalize_field_plots,
                save_intensity_npy=save_intensity_npy,
            )
            for li, layer_field in enumerate(intermediate_fields):
                save_complex_field_plots(
                    layer_field,
                    out_prefix=os.path.join(save_fields_dir, f"2_AfterLayer{li + 1}_{name}"),
                    pixel_size=pixel_size,
                    normalize=normalize_field_plots,
                    save_intensity_npy=False,
                )
            save_complex_field_plots(
                final_field,
                out_prefix=os.path.join(save_fields_dir, f"3_FinalOutput_{name}"),
                pixel_size=pixel_size,
                centers=centers,
                radius=det_radius_px,
                normalize=normalize_field_plots,
                save_intensity_npy=save_intensity_npy,
            )

        power_d1 = torch.sum(intensity_out * det_masks["D1 (+1 Target)"]).item() * pixel_area
        power_d2 = torch.sum(intensity_out * det_masks["D2 (-1 Target)"]).item() * pixel_area

        fraction_matrix[i, 0] = power_d1 / (input_power + eps)
        fraction_matrix[i, 1] = power_d2 / (input_power + eps)

    if save_fields_dir is not None:
        plot_power_matrix(
            cm=fraction_matrix,
            row_labels=modes_to_run,
            col_labels=det_names,
            title=f"Fractional Efficiency ({title_suffix})",
            out_path=os.path.join(save_fields_dir, "fractional_matrix.png"),
        )
        np.save(os.path.join(save_fields_dir, "fractional_matrix.npy"), fraction_matrix)

    p1_d1, p1_d2 = fraction_matrix[0, 0], fraction_matrix[0, 1]
    m1_d1, m1_d2 = fraction_matrix[1, 0], fraction_matrix[1, 1]

    return {
        "plus1_to_D1_pct": p1_d1 * 100.0,
        "plus1_to_D2_pct": p1_d2 * 100.0,
        "minus1_to_D1_pct": m1_d1 * 100.0,
        "minus1_to_D2_pct": m1_d2 * 100.0,
        "xtalk_plus1_dB": 10.0 * math.log10((p1_d2 + eps) / (p1_d1 + eps)),
        "xtalk_minus1_dB": 10.0 * math.log10((m1_d1 + eps) / (m1_d2 + eps)),
    }


def _is_selected_example(val: float, selected_list: List[float], tol: float = 1e-9) -> bool:
    return any(abs(val - s) <= tol for s in selected_list)


# ============================================================
# 6. Configuration & Main Sweep Runner
# ============================================================
class SweepCfg:
    # Paths
    model_path: str = "runs/ODNN_output/final.pt"
    turb_folder: str = "Turbulence Phases"
    out_dir: str = r"C:\Users\niemine6\Downloads\eval_results/misalignment_sweeps"

    # Optional turbulence overlay (0.0 = misalignment-only analysis)
    w0_over_r0: float = 0.0

    # Optical & detector geometry (must match training setup)
    w0: float = 0.5e-3
    base_z: float = 0.5          # Nominal waist-to-Layer-1 propagation distance (m)
    dx_fac: float = 2.7          # Horizontal detector offset factor (dx = W // dx_fac)
    det_radius_m: float = 150e-6 # Circular detector aperture radius (m)

    # Layers to sweep for lateral X/Y misalignment (0 = Layer 1, 1 = Layer 2; [] to skip)
    test_jitter_layers: List[int] = [0, 1]

    # One-at-a-time misalignment sweep grids (set any list to [] to skip that sweep)
    sweep_jitter_dx_mm: List[float] = [-0.25, -0.20, -0.15, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25]
    sweep_jitter_dy_mm: List[float] = [-0.25, -0.20, -0.15, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25]
    sweep_dz_mm: List[float] = [-200.0, -100.0, -50.0, -10.0, 0.0, 10.0, 50.0, 100.0, 200.0]
    sweep_tilt_x_deg: List[float] = [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03]  # Tilt along horizontal (D1-D2) axis
    sweep_tilt_y_deg: List[float] = [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03]  # Tilt along vertical axis

    # Optional full field-map export for baseline + representative misalignment values
    save_example_fields: bool = True
    example_values: Dict[str, List[float]] = {
        "jitter_dx_mm": [0.10],
        "jitter_dy_mm": [0.10],
        "dz_mm": [100.0],
        "tilt_x_deg": [0.02],
        "tilt_y_deg": [0.02],
    }
    normalize_field_plots: bool = True
    save_intensity_npy: bool = True


def main():
    cfg = SweepCfg()

    if not os.path.exists(cfg.model_path):
        raise FileNotFoundError(
            f"Checkpoint not found at '{cfg.model_path}'. "
            "Run `train_odnn_oam_sorter.py` first or update `SweepCfg.model_path`."
        )

    os.makedirs(cfg.out_dir, exist_ok=True)
    example_root = os.path.join(cfg.out_dir, "example_fields")
    if cfg.save_example_fields:
        os.makedirs(example_root, exist_ok=True)

    checkpoint = torch.load(cfg.model_path, map_location=DEVICE, weights_only=False)
    m_cfg = checkpoint["cfg"]
    H, W = m_cfg["H"], m_cfg["W"]
    pixel_size = m_cfg["pixel_size"]
    wavelength = m_cfg["wavelength"]
    num_layers = len(m_cfg["layer_zs"])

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

    beam_configs = {
        "OAM_+1": [(0, 1, 1.0)],
        "OAM_-1": [(0, -1, 1.0)],
        "Superposition": [(0, -1, 1.0), (0, 1, 1.0)],
    }
    turb_phasor = load_turbulence_phasor(cfg.w0_over_r0, cfg.turb_folder, H, W)

    # Circular detector masks (horizontal separation along x / dim -1)
    cx_mid, cy_mid = (W - 1) / 2, (H - 1) / 2
    dx = W // cfg.dx_fac
    centers = {
        "D1 (+1 Target)": (cx_mid + dx, cy_mid),
        "D2 (-1 Target)": (cx_mid - dx, cy_mid),
    }
    det_radius_px = cfg.det_radius_m / pixel_size
    det_masks = get_circular_detector_masks(H, W, centers, radius_px=det_radius_px)
    det_names = list(centers.keys())

    def build_incident_fields(z_m: float, save_waist_dir: Optional[str] = None) -> Dict[str, torch.Tensor]:
        fields_dict = {}
        for name, modes in beam_configs.items():
            incident_field, waist_field = generate_gaussian_vortex_modes(
                modes=modes, w0=cfg.w0, wavelength=wavelength, z=z_m,
                pixel_num_x=H, pixel_num_y=W,
                pixel_size_x=pixel_size, pixel_size_y=pixel_size,
                turb_phasor=turb_phasor,
            )
            if save_waist_dir is not None:
                os.makedirs(save_waist_dir, exist_ok=True)
                save_complex_field_plots(
                    waist_field,
                    out_prefix=os.path.join(save_waist_dir, f"0_InitialWaist_{name}"),
                    pixel_size=pixel_size,
                    normalize=cfg.normalize_field_plots,
                    save_intensity_npy=False,
                )
            fields_dict[name] = incident_field
        return fields_dict

    # ------------------------------------------------------------
    # 0. Nominal Aligned Baseline (reused at 0.0 across all sweeps)
    # ------------------------------------------------------------
    print(f"\n=== Running Aligned Baseline (z = {cfg.base_z:.3f} m, w0/r0 = {cfg.w0_over_r0:.2f}) ===")
    baseline_dir = os.path.join(example_root, "baseline_aligned") if cfg.save_example_fields else None
    fields_base = build_incident_fields(cfg.base_z, save_waist_dir=baseline_dir)

    baseline_metrics = evaluate_point(
        model=model,
        fields_dict=fields_base,
        det_masks=det_masks,
        det_names=det_names,
        centers=centers,
        det_radius_px=det_radius_px,
        pixel_size=pixel_size,
        save_fields_dir=baseline_dir,
        title_suffix="Baseline Aligned",
        normalize_field_plots=cfg.normalize_field_plots,
        save_intensity_npy=cfg.save_intensity_npy,
    )
    print(
        f"  Baseline | +1->D1: {baseline_metrics['plus1_to_D1_pct']:.1f}% (XT {baseline_metrics['xtalk_plus1_dB']:.1f} dB) | "
        f"-1->D2: {baseline_metrics['minus1_to_D2_pct']:.1f}% (XT {baseline_metrics['xtalk_minus1_dB']:.1f} dB)"
    )

    # ------------------------------------------------------------
    # 1. Lateral X & Y Shift Sweeps per Layer
    # ------------------------------------------------------------
    for layer_idx in cfg.test_jitter_layers:
        if layer_idx < 0 or layer_idx >= num_layers:
            print(f"\n[!] Skipping jitter layer index {layer_idx} (model has {num_layers} layers).")
            continue

        layer_num = layer_idx + 1
        layer_label = f"Layer {layer_num}"
        layer_tag = f"layer{layer_num}"

        if cfg.sweep_jitter_dx_mm:
            print(f"\n=== Sweep: {layer_label} Lateral X-Shift ===")
            dx_rows = []
            for dx_mm in cfg.sweep_jitter_dx_mm:
                if abs(dx_mm) < 1e-12:
                    m = dict(baseline_metrics)
                else:
                    save_dir = (
                        os.path.join(example_root, f"{layer_tag}_jitter_dx_{dx_mm:+.2f}mm")
                        if cfg.save_example_fields and _is_selected_example(dx_mm, cfg.example_values.get("jitter_dx_mm", []))
                        else None
                    )
                    m = evaluate_point(
                        model=model, fields_dict=fields_base, det_masks=det_masks, det_names=det_names,
                        centers=centers, det_radius_px=det_radius_px, pixel_size=pixel_size,
                        jitter_layer=layer_idx, jitter_dx_mm=dx_mm, jitter_dy_mm=0.0,
                        save_fields_dir=save_dir, title_suffix=f"{layer_label} dX {dx_mm:+.2f} mm",
                        normalize_field_plots=cfg.normalize_field_plots, save_intensity_npy=cfg.save_intensity_npy,
                    )
                m["jitter_dx_mm"] = dx_mm
                dx_rows.append(m)
                print(
                    f"  {layer_label} dx={dx_mm:+.2f} mm | +1->D1: {m['plus1_to_D1_pct']:.1f}% (XT {m['xtalk_plus1_dB']:.1f} dB) | "
                    f"-1->D2: {m['minus1_to_D2_pct']:.1f}% (XT {m['xtalk_minus1_dB']:.1f} dB)"
                )

            save_sweep_csv(dx_rows, "jitter_dx_mm", os.path.join(cfg.out_dir, f"sweep_{layer_tag}_jitter_dx_mm.csv"))
            save_sweep_line_plots(
                dx_rows, "jitter_dx_mm", f"{layer_label} X-Shift (mm)",
                f"{layer_label} Lateral X-Misalignment", cfg.out_dir, f"sweep_{layer_tag}_jitter_dx"
            )

        if cfg.sweep_jitter_dy_mm:
            print(f"\n=== Sweep: {layer_label} Lateral Y-Shift ===")
            dy_rows = []
            for dy_mm in cfg.sweep_jitter_dy_mm:
                if abs(dy_mm) < 1e-12:
                    m = dict(baseline_metrics)
                else:
                    save_dir = (
                        os.path.join(example_root, f"{layer_tag}_jitter_dy_{dy_mm:+.2f}mm")
                        if cfg.save_example_fields and _is_selected_example(dy_mm, cfg.example_values.get("jitter_dy_mm", []))
                        else None
                    )
                    m = evaluate_point(
                        model=model, fields_dict=fields_base, det_masks=det_masks, det_names=det_names,
                        centers=centers, det_radius_px=det_radius_px, pixel_size=pixel_size,
                        jitter_layer=layer_idx, jitter_dx_mm=0.0, jitter_dy_mm=dy_mm,
                        save_fields_dir=save_dir, title_suffix=f"{layer_label} dY {dy_mm:+.2f} mm",
                        normalize_field_plots=cfg.normalize_field_plots, save_intensity_npy=cfg.save_intensity_npy,
                    )
                m["jitter_dy_mm"] = dy_mm
                dy_rows.append(m)
                print(
                    f"  {layer_label} dy={dy_mm:+.2f} mm | +1->D1: {m['plus1_to_D1_pct']:.1f}% (XT {m['xtalk_plus1_dB']:.1f} dB) | "
                    f"-1->D2: {m['minus1_to_D2_pct']:.1f}% (XT {m['xtalk_minus1_dB']:.1f} dB)"
                )

            save_sweep_csv(dy_rows, "jitter_dy_mm", os.path.join(cfg.out_dir, f"sweep_{layer_tag}_jitter_dy_mm.csv"))
            save_sweep_line_plots(
                dy_rows, "jitter_dy_mm", f"{layer_label} Y-Shift (mm)",
                f"{layer_label} Lateral Y-Misalignment", cfg.out_dir, f"sweep_{layer_tag}_jitter_dy"
            )

    # ------------------------------------------------------------
    # 2. Axial Defocus Sweep (z = base_z + dz)
    # ------------------------------------------------------------
    if cfg.sweep_dz_mm:
        print("\n=== Sweep: Axial Defocus (dz_mm) ===")
        dz_rows = []
        for dz_mm in cfg.sweep_dz_mm:
            if abs(dz_mm) < 1e-12:
                m = dict(baseline_metrics)
            else:
                save_dir = (
                    os.path.join(example_root, f"defocus_dz_{dz_mm:+.1f}mm")
                    if cfg.save_example_fields and _is_selected_example(dz_mm, cfg.example_values.get("dz_mm", []))
                    else None
                )
                fields_dz = build_incident_fields(cfg.base_z + dz_mm * 1e-3)
                m = evaluate_point(
                    model=model, fields_dict=fields_dz, det_masks=det_masks, det_names=det_names,
                    centers=centers, det_radius_px=det_radius_px, pixel_size=pixel_size,
                    save_fields_dir=save_dir, title_suffix=f"Defocus dz {dz_mm:+.1f} mm",
                    normalize_field_plots=cfg.normalize_field_plots, save_intensity_npy=cfg.save_intensity_npy,
                )
            m["dz_mm"] = dz_mm
            dz_rows.append(m)
            print(
                f"  dz={dz_mm:+.1f} mm | +1->D1: {m['plus1_to_D1_pct']:.1f}% (XT {m['xtalk_plus1_dB']:.1f} dB) | "
                f"-1->D2: {m['minus1_to_D2_pct']:.1f}% (XT {m['xtalk_minus1_dB']:.1f} dB)"
            )

        save_sweep_csv(dz_rows, "dz_mm", os.path.join(cfg.out_dir, "sweep_dz_mm.csv"))
        save_sweep_line_plots(dz_rows, "dz_mm", "Axial Defocus dz (mm)", "Axial Defocus", cfg.out_dir, "sweep_dz")

    # ------------------------------------------------------------
    # 3. Input Angular Tilt Sweeps (X-Tilt along D1-D2, Y-Tilt orthogonal)
    # ------------------------------------------------------------
    if cfg.sweep_tilt_x_deg or cfg.sweep_tilt_y_deg:
        k = 2 * math.pi / wavelength
        y_coords = torch.linspace(-H // 2, H // 2 - 1, H, device=DEVICE, dtype=DTYPE) * pixel_size
        x_coords = torch.linspace(-W // 2, W // 2 - 1, W, device=DEVICE, dtype=DTYPE) * pixel_size
        # Y_eval varies along dim 0 (vertical), X_eval varies along dim 1 (horizontal / detector axis)
        Y_eval, X_eval = torch.meshgrid(y_coords, x_coords, indexing="ij")

        if cfg.sweep_tilt_x_deg:
            print("\n=== Sweep: Input X-Tilt (along detector axis) ===")
            tilt_x_rows = []
            for tilt_deg in cfg.sweep_tilt_x_deg:
                if abs(tilt_deg) < 1e-12:
                    m = dict(baseline_metrics)
                else:
                    save_dir = (
                        os.path.join(example_root, f"tilt_x_{tilt_deg:+.2f}deg")
                        if cfg.save_example_fields and _is_selected_example(tilt_deg, cfg.example_values.get("tilt_x_deg", []))
                        else None
                    )
                    phase_ramp = torch.exp(1j * k * math.sin(math.radians(tilt_deg)) * X_eval)
                    fields_tilted = {name: f * phase_ramp for name, f in fields_base.items()}
                    m = evaluate_point(
                        model=model, fields_dict=fields_tilted, det_masks=det_masks, det_names=det_names,
                        centers=centers, det_radius_px=det_radius_px, pixel_size=pixel_size,
                        save_fields_dir=save_dir, title_suffix=f"Input X-Tilt {tilt_deg:+.2f} deg",
                        normalize_field_plots=cfg.normalize_field_plots, save_intensity_npy=cfg.save_intensity_npy,
                    )
                m["tilt_x_deg"] = tilt_deg
                tilt_x_rows.append(m)
                print(
                    f"  tilt_x={tilt_deg:+.2f} deg | +1->D1: {m['plus1_to_D1_pct']:.1f}% (XT {m['xtalk_plus1_dB']:.1f} dB) | "
                    f"-1->D2: {m['minus1_to_D2_pct']:.1f}% (XT {m['xtalk_minus1_dB']:.1f} dB)"
                )

            save_sweep_csv(tilt_x_rows, "tilt_x_deg", os.path.join(cfg.out_dir, "sweep_tilt_x_deg.csv"))
            save_sweep_line_plots(
                tilt_x_rows, "tilt_x_deg", "Input Beam X-Tilt (deg)",
                "Angular X-Tilt", cfg.out_dir, "sweep_tilt_x"
            )

        if cfg.sweep_tilt_y_deg:
            print("\n=== Sweep: Input Y-Tilt (perpendicular to detector axis) ===")
            tilt_y_rows = []
            for tilt_deg in cfg.sweep_tilt_y_deg:
                if abs(tilt_deg) < 1e-12:
                    m = dict(baseline_metrics)
                else:
                    save_dir = (
                        os.path.join(example_root, f"tilt_y_{tilt_deg:+.2f}deg")
                        if cfg.save_example_fields and _is_selected_example(tilt_deg, cfg.example_values.get("tilt_y_deg", []))
                        else None
                    )
                    phase_ramp = torch.exp(1j * k * math.sin(math.radians(tilt_deg)) * Y_eval)
                    fields_tilted = {name: f * phase_ramp for name, f in fields_base.items()}
                    m = evaluate_point(
                        model=model, fields_dict=fields_tilted, det_masks=det_masks, det_names=det_names,
                        centers=centers, det_radius_px=det_radius_px, pixel_size=pixel_size,
                        save_fields_dir=save_dir, title_suffix=f"Input Y-Tilt {tilt_deg:+.2f} deg",
                        normalize_field_plots=cfg.normalize_field_plots, save_intensity_npy=cfg.save_intensity_npy,
                    )
                m["tilt_y_deg"] = tilt_deg
                tilt_y_rows.append(m)
                print(
                    f"  tilt_y={tilt_deg:+.2f} deg | +1->D1: {m['plus1_to_D1_pct']:.1f}% (XT {m['xtalk_plus1_dB']:.1f} dB) | "
                    f"-1->D2: {m['minus1_to_D2_pct']:.1f}% (XT {m['xtalk_minus1_dB']:.1f} dB)"
                )

            save_sweep_csv(tilt_y_rows, "tilt_y_deg", os.path.join(cfg.out_dir, "sweep_tilt_y_deg.csv"))
            save_sweep_line_plots(
                tilt_y_rows, "tilt_y_deg", "Input Beam Y-Tilt (deg)",
                "Angular Y-Tilt", cfg.out_dir, "sweep_tilt_y"
            )

    print(f"\n[+] Misalignment sweeps complete. Results saved under '{cfg.out_dir}'.")


if __name__ == "__main__":
    main()