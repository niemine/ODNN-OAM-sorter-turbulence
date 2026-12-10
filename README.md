# ODNN-OAM-sorter-turbulence
Optimization, turbulence phase-screen generation, misalignment analysis, and metasurface OAM superposition simulation scripts for a two-layer diffractive optical neural network (ODNN) OAM mode sorter.



Repository Structure

--------------------

ODNN_code/

  - train_odnn_oam_sorter.py      : Optimizes the two-layer diffractive phase plates and saves final.pt.

  - eval_odnn_oam_sorter.py       : Evaluates final.pt on OAM +1, -1, and composite beams (with optional turbulence and lateral shift).

  - generate_turbulence_screen.m  : MATLAB script to generate .mat turbulence phase screens sized for the Python simulations.

  - sweep_misalignments.py        : Runs one-at-a-time misalignment sweeps (layer X/Y shift, axial defocus, and X/Y angular tilt).



collimated_OAM/

  - simulate_oam_superposition.m  : MATLAB script to simulate metasurface generation and propagation of OAM superposition beams.

  - analyze_oam_content.m         : MATLAB script to perform OAM spectral decomposition and 2D mode reconstruction on the propagated beam.

  - pillarMask.m                  : Helper function computing discrete nanopillar metasurface phase and transmission masks.

  - angular_spectrum_propagation.m: Helper function for band-limited Angular Spectrum Propagation (ASP) in MATLAB.

  - cleanData.mat                 : Nanopillar phase/transmission lookup table required by pillarMask.m.



requirements.txt                  : Python dependencies.



Installation (Python)

---------------------

Python 3.9+ is recommended. Install dependencies with:



    pip install -r requirements.txt



Note: If you have a CUDA-enabled GPU, install the matching CUDA version of PyTorch from https://pytorch.org/get-started/locally/ for faster runs.



Usage — ODNN Sorter (ODNN_code/)

--------------------------------

Run commands from inside the ODNN_code/ directory (or adjust paths accordingly).



1. Train the ODNN OAM Sorter

    python train_odnn_oam_sorter.py



- Edit parameters (grid size H/W, pixel_size, wavelength, layer_spacing, tv_weights, out_dir) in the Cfg class.

- Press Ctrl+C at any time to stop early and still save the current checkpoint and plots.

- Outputs (default: runs/ODNN_output/):

  - final.pt : Trained model checkpoint and optical configuration required by all evaluation scripts.

  - input_layer1_l{+1,-1}_*.png : Incident beams at Layer 1 (for checking grid size and sampling).

  - phase_layer*.npy / .png : Optimized wrapped phase masks.

  - output_l{+1,-1}_*.png and power_matrix.png/.npy : Output beams and detector coupling matrix.



2. Generate Turbulence Phase Screens (Optional, MATLAB)

    Run generate_turbulence_screen.m in MATLAB.



- Requires FourierPhaseScreen.m from https://github.com/CadeRPhysics/SLTurbulence (not included here as it is third-party code), or any other phase-screen generator that outputs a 2D phase array in radians.

- Set sim_width, sim_height, and pixel_um to match the trained model (default: 1400 x 1400, 2 um).

- Saves Turbulence Phases/Turbulence_w0r0_<val>.mat in MATLAB v7 format for Python compatibility.



3. Evaluate the Trained Sorter

    python eval_odnn_oam_sorter.py



- Set EvalCfg.model_path to your final.pt file (default: runs/ODNN_output/final.pt) and set EvalCfg.out_dir.

- For turbulence, set EvalCfg.w0_over_r0 > 0 and place the matching .mat file in EvalCfg.turb_folder. The phase array dimensions must match (H, W) in final.pt. Set w0_over_r0 = 0.0 for an undisturbed beam.

- For lateral misalignment, set test_jitter_layer (0 = Layer 1, 1 = Layer 2) and jitter_dx_mm / jitter_dy_mm.

- Outputs (default: eval_results/odnn_eval/): loaded phase masks, full-plane fields (waist, Layer 1, intermediate layers, output), zoomed detector views, and fractional power matrices.



4. Misalignment Tolerance Sweeps

    python sweep_misalignments.py



- Set SweepCfg.model_path to your final.pt file and customize the sweep lists (sweep_jitter_dx_mm, sweep_jitter_dy_mm, sweep_dz_mm, sweep_tilt_x_deg, sweep_tilt_y_deg). Set any list to [] to skip it.

- Set save_example_fields = False to generate only CSV tables and tolerance curves.

- Outputs (default: eval_results/misalignment_sweeps/): CSV files, efficiency and crosstalk plots for each sweep, and optional example field maps.



Usage — Collimated OAM Superposition (collimated_OAM/, MATLAB)

--------------------------------------------------------------

Run these scripts from inside the collimated_OAM/ directory (MATLAB R2022a+ recommended).



1. Simulate OAM Superposition Generation and Propagation

    Run simulate_oam_superposition.m in MATLAB.



- Requires pillarMask.m, angular_spectrum_propagation.m, and cleanData.mat in the same folder or on the MATLAB path.

- Edit wavelength, lensRadius, w0, divAngle_deg, OAMs (e.g., [-1, 1]), numPoints, and prop_dist in Section 1.

- Outputs: 2x2 plot of initial and propagated intensity/phase, and saves propagatedBeamOAM_+1_-1_50cm.mat.



2. Analyze OAM Content and Reconstruct Modes

    Run analyze_oam_content.m in MATLAB.



- Loads the .mat file generated by simulate_oam_superposition.m (set input_filename in Section 1).

- Edit ls (OAM spectrum range) and modes_to_plot (modes to reconstruct in 2D) in Section 1.

- Optional: uses slanCM('lavender') from MATLAB File Exchange if installed; otherwise falls back to the built-in 'hot' colormap.

- Outputs: normalized OAM power spectrum bar plot, 2D intensity/phase decomposition plots, and a 2D power-conservation sanity check printed to the command window.
