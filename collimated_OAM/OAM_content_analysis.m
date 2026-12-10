% =========================================================================
% OAM Spectral Decomposition & 2D Mode Reconstruction
% =========================================================================
%
% Performs azimuthal harmonic (OAM) decomposition on a propagated complex
% optical field, plots the normalized OAM power spectrum, reconstructs
% selected 2D OAM components (intensity and phase), and verifies power
% conservation against the full 2D field integral.
%
% Prerequisites
% -------------
% 1. Input `.mat` file produced by `simulate_oam_superposition.m`
%    (default: `propagatedBeamOAM_+1_-1_50cm.mat`), containing `output_field`,
%    `x_out`, and `y_out`.
% 2. MATLAB R2022a+ (uses `tiledlayout` and `clim`).
% 3. Optional: `slanCM` colormap package from MATLAB File Exchange for the
%    'lavender' colormap. If unavailable, the script falls back to 'hot'.
%
% Key Tunable Parameters (Section 1)
% ----------------------------------
% - `input_filename`  : Path to the propagated beam `.mat` file.
% - `ls`              : Range of OAM topological charges to decompose.
% - `modes_to_plot`   : Subset of `ls` to reconstruct and display as 2D maps
%                       (order controls the column order in Figure 2).
% - `n_r`, `n_th`     : Polar interpolation grid resolution (radial, azimuthal).
% - `plot_lim_mm`     : Half-width of the x/y viewing window (mm).
% - `use_shared_clim` : If true, shares one intensity color scale across tiles.
% =========================================================================

clear;
close all;

% =========================================================================
% 1. SETUP PARAMETERS
% =========================================================================
input_filename  = 'propagatedBeamOAM_+1_-1_50cm.mat';

ls              = -9:9;      % OAM topological charges to evaluate
modes_to_plot   = [1, -1];   % Modes to reconstruct and plot (must be in `ls`)

n_r             = 300;       % Radial polar-grid samples
n_th            = 300;       % Azimuthal polar-grid samples

plot_lim_mm     = 1.3;       % Spatial plot window [-plot_lim_mm, +plot_lim_mm]
font_size       = 26;        % Plot font size
use_shared_clim = false;     % Set true to lock all intensity tiles to the same scale

% Validate inputs
if exist(input_filename, 'file') ~= 2
    error(['Input file ''%s'' not found.\n' ...
           'Run `simulate_oam_superposition.m` first or update `input_filename`.'], input_filename);
end
if ~all(ismember(modes_to_plot, ls))
    error('All values in `modes_to_plot` must be included within `ls`.');
end

% Select intensity colormap (use slanCM('lavender') if installed, else fallback)
if exist('slanCM', 'file') == 2
    intensity_cmap = slanCM('lavender');
else
    warning('slanCM not found on MATLAB path; falling back to ''hot'' colormap.');
    intensity_cmap = 'hot';
end

% =========================================================================
% 2. LOAD PROPAGATED FIELD & PREPARE GRIDS
% =========================================================================
data = load(input_filename, 'output_field', 'x_out', 'y_out');
x = data.x_out;
y = data.y_out;
E = data.output_field;

% Polar grid for azimuthal Fourier decomposition
rr = linspace(0, max(abs(x)), n_r);
th = linspace(-pi, pi, n_th);
[TH_polar, RR_polar] = meshgrid(th, rr);
x0s = RR_polar .* cos(TH_polar);
y0s = RR_polar .* sin(TH_polar);

% Cartesian grid for 2D mode reconstruction
[X_cart, Y_cart] = meshgrid(x, y);
R_cart  = sqrt(X_cart.^2 + Y_cart.^2);
TH_cart = atan2(Y_cart, X_cart);

% Interpolate full field once onto polar coordinates
E_rhoPhi = interp2(x, y, E, x0s, y0s, 'spline', 0);

% =========================================================================
% 3. OAM HARMONIC DECOMPOSITION & 2D RECONSTRUCTION
% =========================================================================
Pvals = zeros(size(ls));
reconstructed_fields = cell(numel(modes_to_plot), 1);

for m = 1:numel(ls)
    l0 = ls(m);

    % Azimuthal projection: a_l(r) = (1/sqrt(2*pi)) * integral E(r,phi) exp(-i*l*phi) dphi
    aRho = (1 / sqrt(2 * pi)) * trapz(th, E_rhoPhi .* exp(-1i * l0 * TH_polar), 2);

    % Radial power integration: P_l = integral |a_l(r)|^2 * r dr
    Pvals(m) = trapz(rr, rr(:) .* abs(aRho).^2);

    % Reconstruct 2D field for selected modes
    plot_idx = find(modes_to_plot == l0);
    if ~isempty(plot_idx)
        aRho_2D = interp1(rr, aRho, R_cart, 'spline', 0);
        reconstructed_fields{plot_idx} = (1 / sqrt(2 * pi)) * aRho_2D .* exp(1i * l0 * TH_cart);
    end
end

Pvals_norm = Pvals / sum(Pvals);
disp('OAM mode power [OAM mode, relative power]:');
disp([ls(:), Pvals_norm(:)]);

% =========================================================================
% 4. PLOT 1: OAM POWER SPECTRUM
% =========================================================================
figure('Name', 'OAM Power Spectrum', 'Position', [100, 100, 800, 400]);
bar(ls, Pvals_norm);
xticks(ls(1):2:ls(end));
set(gca, 'FontSize', font_size);
xlabel('m', 'FontSize', font_size);
ylabel('Relative Power', 'FontSize', font_size);

% =========================================================================
% 5. PLOT 2: COMBINED & RECONSTRUCTED 2D FIELDS (INTENSITY & PHASE)
% =========================================================================
n_modes = numel(modes_to_plot);
n_cols  = 1 + n_modes;

all_fields = [{E}; reconstructed_fields];
all_intensities = cellfun(@(f) abs(f).^2, all_fields, 'UniformOutput', false);
max_I = max(cellfun(@(I) max(I(:)), all_intensities));

figure('Name', 'OAM Field Decomposition', 'Position', [150, 150, 460 * n_cols, 800]);
tiledlayout(2, n_cols, 'TileSpacing', 'compact', 'Padding', 'compact');

% --- Row 1: Intensities ---
for col = 1:n_cols
    ax = nexttile(col);
    imagesc(x * 1e3, y * 1e3, all_intensities{col});
    axis equal tight;
    colormap(ax, intensity_cmap);
    if use_shared_clim
        clim(ax, [0, max_I]);
    end
    set(ax, 'FontSize', font_size);
    xlim(ax, [-plot_lim_mm, plot_lim_mm]);
    ylim(ax, [-plot_lim_mm, plot_lim_mm]);
    yticks(ax, [-1, 0, 1]);
    xticklabels(ax, {});

    if col == 1
        ylabel(ax, 'y (mm)');
    else
        yticklabels(ax, {});
    end

    cb = colorbar(ax);
    cb.FontSize = font_size;
    if col == n_cols
        cb.Label.String = 'Intensity (a.u.)';
    end
end

% --- Row 2: Phases ---
for col = 1:n_cols
    ax = nexttile(n_cols + col);
    imagesc(x * 1e3, y * 1e3, angle(all_fields{col}));
    axis equal tight;
    colormap(ax, 'hsv');
    clim(ax, [-pi, pi]);
    set(ax, 'FontSize', font_size);
    xlim(ax, [-plot_lim_mm, plot_lim_mm]);
    ylim(ax, [-plot_lim_mm, plot_lim_mm]);
    yticks(ax, [-1, 0, 1]);
    xlabel(ax, 'x (mm)');

    if col == 1
        ylabel(ax, 'y (mm)');
    else
        yticklabels(ax, {});
    end

    cb = colorbar(ax);
    cb.FontSize = font_size;
    cb.Ticks = [-pi, 0, pi];
    cb.TickLabels = {'-\pi', '0', '\pi'};
    if col == n_cols
        cb.Label.String = 'Phase (rad)';
    end
end

% =========================================================================
% 6. POWER CONSERVATION SANITY CHECK
% =========================================================================
int_E = trapz(y, trapz(x, all_intensities{1}, 2));
mode_powers = zeros(n_modes, 1);

fprintf('\n--- Sanity Check: 2D Intensity Integrals ---\n');
fprintf('Original Field Total Power: %.4e\n', int_E);
for k = 1:n_modes
    mode_powers(k) = trapz(y, trapz(x, all_intensities{k + 1}, 2));
    fprintf('Mode l = %+2d Total Power:    %.4e (%.1f%% of total)\n', ...
        modes_to_plot(k), mode_powers(k), 100 * mode_powers(k) / int_E);
end
fprintf('Sum of Reconstructed Modes: %.4e (%.1f%% of total)\n', ...
    sum(mode_powers), 100 * sum(mode_powers) / int_E);

if int_E >= sum(mode_powers)
    disp('Sanity check passed: Total field power >= sum of reconstructed mode powers.');
else
    warning('Sum of reconstructed mode powers exceeds total field power.');
end