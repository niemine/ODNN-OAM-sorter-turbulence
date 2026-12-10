"""
Two-Layer Diffractive Optical Neural Network (ODNN) OAM Mode Sorter — Training Script
=====================================================================================

Optimizes a stack of diffractive phase plates using band-limited Angular Spectrum
Propagation (ASP) to spatially sort incident Orbital Angular Momentum (OAM) modes
(l = -1, +1) onto separate circular detector regions.

Usage
-----
    python train_odnn_oam_sorter.py

Press Ctrl+C at any time during training to stop early; the script will still save
the current checkpoint and final output figures.

Key Tunable Parameters (see `Cfg` class)
----------------------------------------
- Optical grid & beam: `H`, `W`, `pixel_size`, `wavelength`, `w0`, `z0`
- Architecture: `num_layers`, `layer_spacing`, `to_sensor_z`, `band_limited`
- Detector layout: `dx_fac`, `target_w_px`, `target_margin_px`, `detector_radius_w`
- Optimization: `epochs`, `lr`, `tv_weights` (one phasor total-variation weight per layer), `seed`
- Output location: set `Cfg.out_dir` to change where results are written (default: `runs/ODNN_output`)

Outputs (saved inside `Cfg.out_dir`)
------------------------------------
- `final.pt` : Essential checkpoint containing the trained phase-plate parameters
               (`state_dict`) and optical configuration (`cfg`). Pass this file to
               the evaluation and tolerance-analysis scripts to inspect intermediate
               fields, turbulence robustness, and misalignment sensitivity.
- `input_layer1_l{+1,-1}_{amplitude_hot,phase_hsv,intensity_hot}.png` :
               Incident beam profiles arriving at Layer 1 (saved before training to
               verify that the simulation window is wide enough and free of aliasing
               or edge clipping).
- `phase_layer{1..N}.npy` & `phase_layer{1..N}_hsv.png` : Optimized wrapped phase plates
               (saved in `.npy` normalized to [0, 1] cycles and plotted in [0, 2*pi] rad).
- `output_l{+1,-1}_{amplitude_hot,phase_hsv,intensity_hot}.png` :
               Output-plane beam profiles with circular detector apertures overlaid.
- `intensity_batch.npy` & `final_complex_field_batch.npy` : Raw output-plane tensors.
- `power_matrix.png` & `power_matrix.npy` : Fractional optical power coupled into
               each circular detector aperture for each input OAM mode.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import math
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fft import fft2, ifft2, fftfreq, fftshift, ifftshift

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Global dtype / device policy
# -----------------------------
DTYPE = torch.float32
CDTYPE = torch.complex64
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(DTYPE)


# ============================================================
# 1. Angular Spectrum Propagation (ASP)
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


# ============================================================
# 2. Input OAM Beam Generator
# ============================================================
def generate_gaussian_vortex_modes(
    modes: List[Tuple[int, int, float]],
    w0: float,
    wavelength: float,
    z: float,
    pixel_num_x: int,
    pixel_num_y: int,
    pixel_size_x: float,
    pixel_size_y: float,
) -> torch.Tensor:
    """Generates a unit-power Gaussian beam imprinted with helical OAM phase and propagated by z."""
    mode_field = torch.zeros((pixel_num_x, pixel_num_y), dtype=CDTYPE, device=DEVICE)

    x = torch.linspace(-pixel_num_x // 2, pixel_num_x // 2 - 1, pixel_num_x, device=DEVICE, dtype=DTYPE) * pixel_size_x
    y = torch.linspace(-pixel_num_y // 2, pixel_num_y // 2 - 1, pixel_num_y, device=DEVICE, dtype=DTYPE) * pixel_size_y
    X, Y = torch.meshgrid(x, y, indexing="ij")

    r = torch.sqrt(X ** 2 + Y ** 2)
    phi = torch.atan2(Y, X)

    gaussian_envelope = math.sqrt(2 / math.pi) * (1 / w0) * torch.exp(-(r ** 2) / (w0 ** 2))

    for mode in modes:
        _, l = mode[:2]
        amp = 1.0 if len(mode) == 2 else float(mode[2])

        field_at_waist = amp * gaussian_envelope * torch.exp(1j * l * phi)

        if z != 0:
            field_propagated = angular_spectrum_propagation(
                field_at_waist,
                propagation_distance=z,
                wavelength=wavelength,
                pixel_size=pixel_size_x,
                padding=True,
                band_limited=True,
            )
        else:
            field_propagated = field_at_waist

        mode_field = mode_field + field_propagated

    return mode_field


# ============================================================
# 3. Diffractive Phase-Plate Model
# ============================================================
class PhasePlates(nn.Module):
    """Stack of trainable [0, 2*pi] phase plates parameterized via unconstrained logits `theta`."""

    def __init__(
        self,
        layer_zs: List[float],
        to_sensor_z: float,
        wavelength: float = 940e-9,
        pixel_size: float = 2e-6,
        image_size: int = 1400,
        band_limited: bool = True,
        init_phase: float = math.pi,
        init_eps: float = 1e-6,
    ):
        super().__init__()
        self.layer_zs = list(layer_zs)
        self.to_sensor_z = float(to_sensor_z)
        self.wavelength = float(wavelength)
        self.pixel_size = float(pixel_size)
        self.image_size = int(image_size)
        self.band_limited = bool(band_limited)
        self.init_eps = float(init_eps)

        self.theta = nn.Parameter(
            torch.empty(len(self.layer_zs), self.image_size, self.image_size, dtype=DTYPE)
        )
        self.init_uniform(init_phase)

    @torch.no_grad()
    def init_uniform(self, phase_radians: float = math.pi):
        """Initializes all phase-plate pixels to a uniform phase in [0, 2*pi]."""
        y = phase_radians / (2 * math.pi)
        y_clamped = min(max(y, self.init_eps), 1.0 - self.init_eps)
        theta0 = float(math.log(y_clamped) - math.log(1.0 - y_clamped))
        self.theta.data.fill_(theta0)

    def _phase_from_theta(self) -> torch.Tensor:
        return 2 * math.pi * torch.sigmoid(self.theta)

    def forward(self, input_field: torch.Tensor, return_field: bool = False):
        batched = input_field.dim() == 3
        field = input_field if batched else input_field.unsqueeze(0)
        phases = self._phase_from_theta()

        for li in range(len(self.layer_zs)):
            field = field * torch.exp(1j * phases[li].unsqueeze(0))

            if li < len(self.layer_zs) - 1:
                field = angular_spectrum_propagation(
                    field,
                    self.layer_zs[li],
                    self.wavelength,
                    self.pixel_size,
                    padding=True,
                    band_limited=self.band_limited,
                )

        field = angular_spectrum_propagation(
            field,
            self.to_sensor_z,
            self.wavelength,
            self.pixel_size,
            padding=True,
            band_limited=self.band_limited,
        )
        intensity = (field.abs() ** 2).real

        if not batched:
            intensity = intensity.squeeze(0)
            field = field.squeeze(0)

        if return_field:
            return intensity, field
        return intensity

    @torch.no_grad()
    def wrapped_masks(self) -> List[torch.Tensor]:
        phi = self._phase_from_theta()
        return [phi[i].detach().clone() for i in range(len(self.layer_zs))]


# ============================================================
# 4. Targets, Loss, and Detector Evaluation Helpers
# ============================================================
def make_gaussian_spot(H: int, W: int, cx: float, cy: float, w_px: float, pix_size: float) -> torch.Tensor:
    """Creates a unit-energy 2D Gaussian intensity target centered at pixel (cx, cy)."""
    yy = torch.arange(H, device=DEVICE, dtype=DTYPE)
    xx = torch.arange(W, device=DEVICE, dtype=DTYPE)
    Y, X = torch.meshgrid(yy, xx, indexing="ij")
    w = pix_size * w_px
    g = torch.exp(-2 * ((X - cx) ** 2 + (Y - cy) ** 2) / (w_px ** 2))
    return (2 / (math.pi * w ** 2)) * g / (1 + 1e-12)


def detector_centers(H: int, W: int, dx_fac: float, margin_px: int = 0) -> Dict[str, Tuple[float, float]]:
    """Computes symmetric horizontal detector center coordinates (Q1, Q2) in pixels."""
    cx_mid, cy_mid = (W - 1) / 2, (H - 1) / 2
    dx = (W // dx_fac) - margin_px
    return {
        "Q1": (cx_mid - dx, cy_mid),
        "Q2": (cx_mid + dx, cy_mid),
    }


def build_oam_targets(
    H: int,
    W: int,
    w_px: float,
    pix_size: float,
    dx_fac: float,
    margin_px: int = 0,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, Tuple[float, float]]]:
    centers = detector_centers(H, W, dx_fac=dx_fac, margin_px=margin_px)
    mapping = {-1: "Q1", 1: "Q2"}
    targets = {l: make_gaussian_spot(H, W, *centers[q], w_px, pix_size) for l, q in mapping.items()}
    return targets, centers


def routing_loss(intensities: torch.Tensor, target_stack: torch.Tensor) -> torch.Tensor:
    """Mean target-power-normalized MSE between output intensities and target Gaussian spots."""
    B = intensities.shape[0]
    total_loss = 0.0
    for i in range(B):
        raw_mse = F.mse_loss(intensities[i], target_stack[i])
        target_power = F.mse_loss(target_stack[i], torch.zeros_like(target_stack[i])) + 1e-12
        total_loss += raw_mse / target_power
    return total_loss / B


def get_circular_detector_masks(
    H: int, W: int, centers: Dict[str, Tuple[float, float]], radius_px: float
) -> Dict[str, torch.Tensor]:
    yy = torch.arange(H, device=DEVICE, dtype=DTYPE)
    xx = torch.arange(W, device=DEVICE, dtype=DTYPE)
    Y, X = torch.meshgrid(yy, xx, indexing="ij")

    masks = {}
    for name, (cx, cy) in centers.items():
        masks[name] = torch.where((X - cx) ** 2 + (Y - cy) ** 2 <= radius_px ** 2, 1.0, 0.0)
    return masks


def compute_power_matrix(
    intensities: torch.Tensor, detector_masks: Dict[str, torch.Tensor], pixel_size: float
) -> Tuple[np.ndarray, List[str]]:
    """Integrates output optical power within each circular detector aperture."""
    B = intensities.shape[0]
    quad_names = ["Q1", "Q2"]
    pm = np.zeros((B, len(quad_names)))
    pixel_area = pixel_size ** 2
    with torch.no_grad():
        for i in range(B):
            for j, q_name in enumerate(quad_names):
                pm[i, j] = torch.sum(intensities[i] * detector_masks[q_name]).item() * pixel_area
    return pm, quad_names


# ============================================================
# 5. Plotting Helpers
# ============================================================
def _save_imshow(
    arr: np.ndarray,
    cmap: str,
    out_path: str,
    pixel_size: float,
    vmin=None,
    vmax=None,
    centers=None,
    radius=None,
):
    H, W = arr.shape
    half_w_mm = (W * pixel_size) / 2 * 1e3
    half_h_mm = (H * pixel_size) / 2 * 1e3
    extent = [-half_w_mm, half_w_mm, -half_h_mm, half_h_mm]

    plt.figure(figsize=(6, 5), dpi=160)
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

    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xlabel("x (mm)")
    plt.ylabel("y (mm)")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def save_field_plots(
    field: torch.Tensor,
    intensity: torch.Tensor,
    out_prefix: str,
    pixel_size: float,
    centers=None,
    radius=None,
):
    """Saves amplitude, phase, and intensity PNGs for a complex optical field."""
    f_cpu = field.detach().to("cpu")
    amp = torch.abs(f_cpu).numpy()
    phs = torch.angle(f_cpu).numpy()
    img = intensity.detach().to("cpu").numpy()

    _save_imshow(amp, cmap="hot", out_path=f"{out_prefix}_amplitude_hot.png",
                 pixel_size=pixel_size, centers=centers, radius=radius)
    _save_imshow(phs, cmap="hsv", out_path=f"{out_prefix}_phase_hsv.png",
                 pixel_size=pixel_size, vmin=-np.pi, vmax=np.pi, centers=centers, radius=radius)
    _save_imshow(img, cmap="hot", out_path=f"{out_prefix}_intensity_hot.png",
                 pixel_size=pixel_size, centers=centers, radius=radius)


def save_phase_mask_plot(mask_radians: torch.Tensor, out_path: str, pixel_size: float):
    m = mask_radians.detach().to("cpu").numpy()
    _save_imshow(m, cmap="hsv", out_path=out_path, pixel_size=pixel_size, vmin=0.0, vmax=2 * np.pi)


def plot_power_matrix(pm: np.ndarray, row_labels: List[str], col_labels: List[str], out_path: str):
    plt.figure(figsize=(6, 5), dpi=160)
    sns.heatmap(pm, annot=True, fmt=".1%", cmap="Blues", xticklabels=col_labels, yticklabels=row_labels)
    plt.ylabel("Input Mode")
    plt.xlabel("Output Detector")
    plt.title("Detector Power Matrix")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


# ============================================================
# 6. Configuration & Training Loop
# ============================================================
class Cfg:
    # Simulation grid & optical parameters
    H: int = 1400
    W: int = 1400
    pixel_size: float = 2e-6
    wavelength: float = 940e-9
    w0: float = 0.5e-3
    z0: float = 0.5  # Free-space propagation from waist to Layer 1 (m)

    # Diffractive stack geometry
    num_layers: int = 2
    # layer spacing takes into account the decreased diffraction in substrate
    # 60 mm physical gap - 0.381 mm sapphire thickness + (0.381 mm / n_sapphire), n = 1.76
    layer_spacing: float = 60e-3 - 0.381e-3 + (0.381e-3 / 1.76)
    to_sensor_z: float = 300e-3  # Distance from last phase plate to sensor plane (m)

    # Target & detector geometry
    dx_fac: float = 2.7  # Horizontal detector offset factor (dx = W // dx_fac)
    target_w_px: float = round(75e-6 / pixel_size)
    target_margin_px: int = 0
    detector_radius_w: float = 2  # Circular detector radius in units of target_w_px

    # Optimization hyperparameters
    epochs: int = 1000
    lr: float = 0.1
    band_limited: bool = True
    tv_weights: List[float] = [0.4, 0.4]  # Phasor TV regularization weight per layer

    # Output directory & reproducibility
    out_dir: str = "runs/ODNN_output"
    seed: int = 326


def build_oam_batch(ls, p, w0, wavelength, z0, H, W, pixel_size, targets_map):
    fields = [
        generate_gaussian_vortex_modes(
            modes=[(p, l, 1.0)],
            w0=w0,
            wavelength=wavelength,
            z=z0,
            pixel_num_x=H,
            pixel_num_y=W,
            pixel_size_x=pixel_size,
            pixel_size_y=pixel_size,
        )
        for l in ls
    ]
    return torch.stack(fields, dim=0).to(DEVICE), torch.stack([targets_map[l] for l in ls], dim=0).to(DEVICE)


def main():
    cfg = Cfg()
    if len(cfg.tv_weights) < cfg.num_layers:
        raise ValueError(
            f"Cfg.tv_weights has {len(cfg.tv_weights)} entries, but num_layers={cfg.num_layers}."
        )

    os.makedirs(cfg.out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    layer_zs = [cfg.layer_spacing] * cfg.num_layers

    # Build incident OAM modes (propagated to Layer 1) and target Gaussian spots
    targets_map, centers_coords = build_oam_targets(
        cfg.H, cfg.W, w_px=cfg.target_w_px, pix_size=cfg.pixel_size,
        dx_fac=cfg.dx_fac, margin_px=cfg.target_margin_px
    )
    ls = (-1, 1)
    fields, target_stack = build_oam_batch(
        ls=ls, p=0, w0=cfg.w0, wavelength=cfg.wavelength, z0=cfg.z0,
        H=cfg.H, W=cfg.W, pixel_size=cfg.pixel_size, targets_map=targets_map
    )

    # Save incident beams arriving at Layer 1 to verify grid size and numerical sampling
    pixel_area = cfg.pixel_size ** 2
    for i, l in enumerate(ls):
        input_intensity = (torch.abs(fields[i]) ** 2).real
        retained_power = torch.sum(input_intensity).item() * pixel_area
        print(f"Input l={l:+d} at Layer 1 | Grid-retained power: {retained_power:.4f}")
        save_field_plots(
            field=fields[i],
            intensity=input_intensity,
            out_prefix=os.path.join(cfg.out_dir, f"input_layer1_l{l:+d}"),
            pixel_size=cfg.pixel_size,
        )

    model = PhasePlates(
        layer_zs=layer_zs,
        to_sensor_z=cfg.to_sensor_z,
        wavelength=cfg.wavelength,
        pixel_size=cfg.pixel_size,
        image_size=cfg.H,
        band_limited=cfg.band_limited,
        init_phase=math.pi,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    # --------------- Training Loop ---------------
    t0 = time.time()
    epoch_reached = 0
    final_loss_val = float("nan")

    print(f"\nDevice: {DEVICE} | Saving outputs to '{cfg.out_dir}'")
    print("Starting training... Press Ctrl+C to stop early and save current progress.\n")

    try:
        for epoch in range(1, cfg.epochs + 1):
            epoch_reached = epoch
            model.train()
            intensities = model(fields)

            route_loss = routing_loss(intensities, target_stack)

            # Layer-specific phasor total variation (TV) regularization for smooth, fabricable masks
            weighted_tv_loss = 0.0
            for li, phase_mask in enumerate(model._phase_from_theta()):
                phasor = torch.exp(1j * phase_mask)
                diff_y = torch.mean(torch.abs(phasor[1:, :] - phasor[:-1, :]))
                diff_x = torch.mean(torch.abs(phasor[:, 1:] - phasor[:, :-1]))
                weighted_tv_loss += cfg.tv_weights[li] * (diff_y + diff_x)

            loss = route_loss + weighted_tv_loss
            final_loss_val = loss.item()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"[{epoch:04d}/{cfg.epochs}] Total: {final_loss_val:.4e} | "
                    f"Route: {route_loss.item():.4e} | Weighted TV: {weighted_tv_loss.item():.4e}"
                )

    except KeyboardInterrupt:
        print(f"\n[!] Training stopped early at epoch {epoch_reached}. Saving current checkpoint and outputs...")

    print(f"\nTraining finished in {time.time() - t0:.1f}s. Final loss = {final_loss_val:.6e}")

    # --------------- Save Checkpoint (`final.pt`) ---------------
    checkpoint_path = os.path.join(cfg.out_dir, "final.pt")
    torch.save(
        {
            "epoch": epoch_reached,
            "state_dict": model.state_dict(),
            "final_loss": final_loss_val,
            "cfg": {
                "H": cfg.H,
                "W": cfg.W,
                "pixel_size": cfg.pixel_size,
                "wavelength": cfg.wavelength,
                "layer_zs": layer_zs,
                "to_sensor_z": cfg.to_sensor_z,
            },
        },
        checkpoint_path,
    )

    # --------------- Save Phase Masks, Output Beams & Power Matrix ---------------
    with torch.no_grad():
        model.eval()

        # Optimized phase plates
        for i, ph in enumerate(model.wrapped_masks()):
            np.save(os.path.join(cfg.out_dir, f"phase_layer{i + 1}.npy"), ph.cpu().numpy() / (2 * np.pi))
            save_phase_mask_plot(
                ph,
                out_path=os.path.join(cfg.out_dir, f"phase_layer{i + 1}_hsv.png"),
                pixel_size=cfg.pixel_size,
            )

        # Output-plane beams
        intensities, final_field = model(fields, return_field=True)
        np.save(os.path.join(cfg.out_dir, "intensity_batch.npy"), intensities.cpu().numpy())
        np.save(os.path.join(cfg.out_dir, "final_complex_field_batch.npy"), final_field.cpu().numpy())

        det_radius_px = cfg.detector_radius_w * cfg.target_w_px
        for i, l in enumerate(ls):
            save_field_plots(
                field=final_field[i],
                intensity=intensities[i],
                out_prefix=os.path.join(cfg.out_dir, f"output_l{l:+d}"),
                pixel_size=cfg.pixel_size,
                centers=centers_coords,
                radius=det_radius_px,
            )

        # Detector power matrix
        det_masks = get_circular_detector_masks(cfg.H, cfg.W, centers_coords, radius_px=det_radius_px)
        power_mat, qnames = compute_power_matrix(intensities, det_masks, pixel_size=cfg.pixel_size)

        print("\nDetector Power Matrix (fractional power):")
        print(power_mat)

        plot_power_matrix(
            power_mat,
            row_labels=[f"l={l:+d}" for l in ls],
            col_labels=qnames,
            out_path=os.path.join(cfg.out_dir, "power_matrix.png"),
        )
        np.save(os.path.join(cfg.out_dir, "power_matrix.npy"), power_mat)

    print(f"\n[+] Saved checkpoint ('{checkpoint_path}'), Layer 1 inputs, phase plates, output beams, and power matrix.")


if __name__ == "__main__":
    main()