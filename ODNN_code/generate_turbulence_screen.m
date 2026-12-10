% =========================================================================
% Atmospheric Turbulence Phase-Screen Generator for ODNN OAM Simulations
% =========================================================================
%
% Generates a 2D Kolmogorov/subharmonic atmospheric turbulence phase screen
% (in radians) sized to match the Python ODNN OAM sorter simulations and
% saves it as a `.mat` file readable by `eval_odnn_oam_sorter.py`.
%
% External Dependency
% -------------------
% This script calls `FourierPhaseScreen.m` from:
%     https://github.com/CadeRPhysics/SLTurbulence
%
% That function is NOT included in this repository because it is third-party
% code. Download `FourierPhaseScreen.m` from the link above and place it on
% your MATLAB path (or in the same folder as this script). Alternatively,
% you may substitute any other turbulence phase-screen generator in Section 2
% that returns a 2D phase array in radians of size [sim_height, sim_width].
%
% Key Tunable Parameters (Section 1)
% ----------------------------------
% - `sim_width`, `sim_height`, `pixel_um` : Must match the grid dimensions
%   and pixel size stored in `final.pt` (default: 1400 x 1400, 2 um).
% - `w0_mm`      : Incident Gaussian beam waist radius at z = 0 (mm).
% - `w0_over_r0` : Dimensionless turbulence strength (0 = none, 0.4 = moderate).
% - `seed`       : Random seed for reproducible phase-screen realizations.
% - `out_dir`    : Output folder (default: 'Turbulence Phases').
%
% Output
% ------
% - `<out_dir>/Turbulence_w0r0_<w0_over_r0>.mat` containing `turb_phase_rad`
%   (single-precision 2D phase map in radians, saved in MATLAB v7 format for
%   compatibility with `scipy.io.loadmat`).
% =========================================================================

clear;
close all;

% =========================================================================
% 1. SETUP PARAMETERS
% =========================================================================
% Simulation grid (must match `Cfg` in `train_odnn_oam_sorter.py`)
sim_width  = 1400;   % Grid width (pixels)
sim_height = 1400;   % Grid height (pixels)
pixel_um   = 2.0;    % Pixel pitch (microns)

% Turbulence parameters
w0_mm            = 0.5;   % Beam waist radius (mm)
w0_over_r0       = 0.40;  % Turbulence strength (0 = None, 0.4 = Moderate, >1 = Strong)
seed             = 324;   % Random seed for repeatability
num_subharmonics = 5;     % Subharmonic levels (5 is sufficient per https://doi.org/10.1364/AOP.538883)

% Output directory
out_dir = 'Turbulence Phases';

dx_meters = pixel_um * 1e-6;

% =========================================================================
% 2. GENERATE TURBULENCE PHASE SCREEN (RADIANS)
% =========================================================================
fprintf('Generating turbulence phase screen (w0/r0 = %.2f, seed = %d)...\n', w0_over_r0, seed);

if w0_over_r0 <= 1e-6
    % Zero turbulence -> flat phase screen
    turb_phase_rad = zeros(sim_height, sim_width, 'single');
else
    if exist('FourierPhaseScreen', 'file') ~= 2
        error(['FourierPhaseScreen.m was not found on the MATLAB path.\n' ...
               'Download it from https://github.com/CadeRPhysics/SLTurbulence ' ...
               'or replace Section 2 with your preferred phase-screen generator.']);
    end

    % Fried coherence parameter r0 (meters)
    r0_meters = (w0_mm * 1e-3) / w0_over_r0;

    % Generate on a square grid for isotropic statistics, then center-crop if rectangular
    N_square = max(sim_width, sim_height);
    turb_phase_square = FourierPhaseScreen(N_square, dx_meters, r0_meters, seed, num_subharmonics);

    y_start = floor((N_square - sim_height) / 2) + 1;
    y_end   = y_start + sim_height - 1;
    x_start = floor((N_square - sim_width) / 2) + 1;
    x_end   = x_start + sim_width - 1;

    turb_phase_rad = single(turb_phase_square(y_start:y_end, x_start:x_end));
end

% =========================================================================
% 3. SAVE & VISUALIZE
% =========================================================================
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

% Save in MATLAB v7 format so Python's `scipy.io.loadmat` can read it directly
output_filename = fullfile(out_dir, sprintf('Turbulence_w0r0_%.2f.mat', w0_over_r0));
save(output_filename, 'turb_phase_rad', '-v7');
fprintf('Saved phase screen (%dx%d, rad) to %s\n', sim_height, sim_width, output_filename);

% Display wrapped phase in [-pi, pi]
wrapped_phase = mod(double(turb_phase_rad) + pi, 2*pi) - pi;

figure('Name', 'Turbulence Phase Screen');
imagesc(wrapped_phase);
axis equal tight;
colormap hsv;
cb = colorbar;
clim([-pi, pi]);
cb.Ticks = [-pi, 0, pi];
cb.TickLabels = {'-\pi', '0', '\pi'};
cb.Label.String = 'Phase (rad)';
title(sprintf('Turbulence Phase Screen (w_0/r_0 = %.2f, seed = %d)', w0_over_r0, seed));
xlabel('X (pixels)');
ylabel('Y (pixels)');