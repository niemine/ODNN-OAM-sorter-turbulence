% =========================================================================
% Metasurface OAM Superposition Beam Generation & Propagation
% =========================================================================
%
% Simulates the generation and free-space propagation of an Orbital Angular
% Momentum (OAM) superposition beam produced by a discrete nanopillar
% metasurface using band-limited Angular Spectrum Propagation (ASP).
%
% Required Files (on MATLAB path or in the same directory)
% --------------------------------------------------------
% - `pillarMask.m`                   : Computes discrete metasurface phase
%                                      and transmission profiles.
% - `angular_spectrum_propagation.m` : Band-limited ASP propagator.
% - `cleanData.mat`                  : Nanopillar phase/transmission lookup
%                                      table loaded by `pillarMask.m`.
%
% Key Tunable Parameters (Section 1)
% ----------------------------------
% - `wavelength`   : Optical wavelength (m).
% - `lensRadius`   : Circular metasurface aperture radius (m).
% - `w0`           : Incident Gaussian beam waist radius on the metasurface (m).
% - `divAngle_deg` : Source half-divergence angle (deg), used to compute the
%                    effective focal distance `FL` for wavefront curvature.
% - `OAMs`         : Vector of topological charges (e.g., `[-1, 1]`).
% - `numPoints`    : Number of discrete metasurface phase levels.
% - `prop_dist`    : Free-space propagation distance (m).
% - `pad_factor`   : Observation-window padding factor (1 = pad by 1x array
%                    width on each side to capture beam divergence).
%
% Output
% ------
% - Saves a `.mat` file containing `output_field`, `initial_field`,
%   `gaussprofile`, `x_out`, `y_out`, `x_in`, and `y_in`.
% - Displays a 2x2 summary figure of initial and propagated intensity/phase.
% =========================================================================

clear;
close all;

% =========================================================================
% 1. SETUP PARAMETERS
% =========================================================================
% Optical & metasurface parameters
wavelength   = 940e-9;     % Wavelength (m)
lensRadius   = 700e-6;     % Metasurface aperture radius (m)
w0           = 500e-6;     % Gaussian beam waist at metasurface (m)
divAngle_deg = 10;         % Source half-divergence angle (deg)
FL           = w0 / tand(divAngle_deg);  % Effective focal distance (m)

OAMs         = [-1, 1];    % Superposed OAM topological charges
deflAngle    = 0;          % Beam deflection angle (deg)
numPoints    = 14;         % Number of discrete nanopillar phase levels

% Propagation parameters
prop_dist    = 0.5;        % Free-space propagation distance (m)
pad_factor   = 1;          % Manual zero-padding multiplier for observation window
padding_flag = true;       % Enable internal FFT zero-padding inside ASP
band_limited = true;       % Enable band-limited angular spectrum transfer function
k_filter     = true;       % Enable circular k-space low-pass filter

% Output file
output_filename = 'propagatedBeamOAM_+1_-1_50cm.mat';

% Verify required nanopillar lookup table is accessible
if exist('cleanData.mat', 'file') ~= 2
    error('Required file ''cleanData.mat'' was not found on the MATLAB path.');
end

fprintf('Focal distance FL = %.3f mm | Propagation z = %.2f m\n', FL * 1e3, prop_dist);

% =========================================================================
% 2. GENERATE METASURFACE PHASE & TRANSMISSION MASKS
% =========================================================================
[phaseMap, transMap, ~, xMap, yMap, ~, ~, ~, ~] = ...
    pillarMask(lensRadius, OAMs, FL, numPoints, deflAngle);

% =========================================================================
% 3. CONSTRUCT INITIAL COMPLEX FIELD AT METASURFACE PLANE
% =========================================================================
[X, Y] = meshgrid(xMap, yMap);
R = sqrt(X.^2 + Y.^2);
R_mask = (R <= lensRadius);
k0 = 2 * pi / wavelength;

% Incident spherical wavefront curvature from a divergent source at distance FL
curvature = exp(1i * k0 * (sqrt(R.^2 + FL^2) - FL));

% Incident Gaussian amplitude envelope
gaussprofile = exp(-(R.^2) / (w0^2));

% Total complex field immediately after the metasurface
initial_field = gaussprofile .* sqrt(transMap) .* exp(1i * phaseMap) .* curvature .* R_mask;
clear curvature phaseMap transMap R_mask X Y R;

% =========================================================================
% 4. PAD OBSERVATION WINDOW & PROPAGATE VIA ANGULAR SPECTRUM METHOD
% =========================================================================
pad_size = round(size(initial_field, 1) * pad_factor);
padded_initial_field = padarray(initial_field, [pad_size, pad_size], 0, 'both');

pixel_size = abs(xMap(2) - xMap(1));
[Ny_pad, Nx_pad] = size(padded_initial_field);
xMap_pad = (-(Nx_pad - 1)/2 : (Nx_pad - 1)/2) * pixel_size;
yMap_pad = (-(Ny_pad - 1)/2 : (Ny_pad - 1)/2) * pixel_size;

output_field = angular_spectrum_propagation( ...
    padded_initial_field, prop_dist, wavelength, pixel_size, ...
    padding_flag, band_limited, k_filter);

% =========================================================================
% 5. VISUALIZE INITIAL & PROPAGATED FIELDS
% =========================================================================
figure('Name', 'OAM Superposition Propagation', 'Position', [100, 100, 1000, 750]);

x_lim_mm = [xMap_pad(1), xMap_pad(end)] * 1e3;
y_lim_mm = [yMap_pad(1), yMap_pad(end)] * 1e3;

% Initial Intensity
subplot(2, 2, 1);
imagesc(x_lim_mm, y_lim_mm, abs(padded_initial_field).^2);
axis equal tight;
colormap(gca, 'hot');
c1 = colorbar;
c1.Label.String = 'Intensity (a.u.)';
title('Initial Field Intensity');
xlabel('x (mm)');
ylabel('y (mm)');
set(gca, 'FontSize', 14);

% Propagated Intensity
subplot(2, 2, 2);
imagesc(x_lim_mm, y_lim_mm, abs(output_field).^2);
axis equal tight;
colormap(gca, 'hot');
c2 = colorbar;
c2.Label.String = 'Intensity (a.u.)';
title(sprintf('Propagated Intensity (z = %g m)', prop_dist));
xlabel('x (mm)');
ylabel('y (mm)');
set(gca, 'FontSize', 14);

% Initial Phase
subplot(2, 2, 3);
imagesc(x_lim_mm, y_lim_mm, angle(padded_initial_field));
axis equal tight;
colormap(gca, 'hsv');
clim([-pi, pi]);
c3 = colorbar;
c3.Ticks = [-pi, 0, pi];
c3.TickLabels = {'-\pi', '0', '\pi'};
c3.Label.String = 'Phase (rad)';
title('Initial Field Phase');
xlabel('x (mm)');
ylabel('y (mm)');
set(gca, 'FontSize', 14);

% Propagated Phase
subplot(2, 2, 4);
imagesc(x_lim_mm, y_lim_mm, angle(output_field));
axis equal tight;
colormap(gca, 'hsv');
clim([-pi, pi]);
c4 = colorbar;
c4.Ticks = [-pi, 0, pi];
c4.TickLabels = {'-\pi', '0', '\pi'};
c4.Label.String = 'Phase (rad)';
title(sprintf('Propagated Phase (z = %g m)', prop_dist));
xlabel('x (mm)');
ylabel('y (mm)');
set(gca, 'FontSize', 14);

% =========================================================================
% 6. SAVE RESULTS
% =========================================================================
x_out = xMap_pad;
y_out = yMap_pad;
x_in  = xMap;
y_in  = yMap;

save(output_filename, 'output_field', 'initial_field', 'gaussprofile', 'x_out', 'y_out', 'x_in', 'y_in');
fprintf('Saved propagated beam data to %s\n', output_filename);