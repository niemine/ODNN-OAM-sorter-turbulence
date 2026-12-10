# ODNN-OAM-sorter-turbulence
Optimization, turbulence phase-screen generation, and optical channel impairment analysis scripts for a diffractive optical neural network (ODNN) OAM mode sorter.


Note on PyTorch & GPU support: requirements.txt installs the default torch package. If you are running on a CUDA-enabled GPU, install the matching CUDA build from pytorch.org for significantly faster optimization and propagation.

How to use

1. Train the ODNN OAM SorterRun the optimization script to design the two-layer diffractive phase plates using band-limited Angular Spectrum Propagation:python train_odnn_oam_sorter.py

Configuration: Adjust optical grid size (H, W, pixel_size), wavelength, layer spacing, detector geometry, regularization (tv_weights), and output directory (out_dir) inside the Cfg class.Early stopping: Press Ctrl+C at any point during training to stop early and still save the current model and figures.Key outputs (in runs/ODNN_output/ by default):final.pt — Essential checkpoint containing the trained phase-plate parameters (state_dict) and optical configuration (cfg) required by all downstream evaluation scripts.input_layer1_l{+1,-1}_*.png — Incident beams arriving at Layer 1 (for verifying grid size and sampling).phase_layer{1..N}.{npy, _hsv.png} — Optimized wrapped phase masks.output_l{+1,-1}_*.png & power_matrix.{png, npy} — Output-plane beam profiles and fractional power coupled into each circular detector aperture.

2. Evaluate the Trained SorterOnce final.pt is generated, run the evaluation script to inspect intermediate fields, zoomed-in detector spots, and performance on OAM $\ell = +1$, $\ell = -1$, and composite superposition beams:python eval_odnn_oam_sorter.py


Configuration: Update EvalCfg.model_path to point to your final.pt file (defaults to runs/ODNN_output/final.pt) and set EvalCfg.out_dir for the output plots.

Optional turbulence: Set EvalCfg.w0_over_r0 > 0 and place the corresponding .mat phase screen at <turb_folder>/Turbulence_w0r0_<w0_over_r0:.2f>.mat. The 2D phase array (in radians) must match the exact (H, W) grid dimensions stored in final.pt (e.g., 1400 x 1400). Set w0_over_r0 = 0.0 for an undisturbed beam.

Optional lateral misalignment: Set test_jitter_layer (0 = Layer 1, 1 = Layer 2) along with jitter_dx_mm / jitter_dy_mm to test zero-padded lateral shifts.

Key outputs (in eval_results/odnn_eval/ by default):LoadedPhase_Layer{1..N}.{npy, _hsv.png} — Trained phase masks extracted from final.pt.0_InitialWaist_*, 1_IncidentOnL1_*, 2_AfterLayer*, 3_FinalOutput_* — Amplitude, intensity (cmr.lavender), and phase (hsv) maps at every plane.3_FinalOutput_*_zoom_{D1,D2}_*.png — Magnified amplitude, intensity, and phase views centered on each target detector aperture.fractional_matrix_*.{png, npy} — Full (3×2) and single-mode (2×2) fractional power coupling matrices.
