# radar_processing_scripts

A collection of Python and shell scripts for processing, quality-controlling, calibrating, and analyzing weather radar observations (DWD, BoXPol/JuXPol, DMI/Turkey) and ICON-EMVORADO forward-simulated radar volumes.

## Status
**Actively maintained.** This repository is under ongoing development in support of active research; core processing pipelines and interactive visualization tools are regularly updated, while some exploratory/test scripts reflect older workflow iterations.

## Overview of Scripts

### Core Libraries & Environment
- `utils.py` — Main utility library for radar I/O (NetCDF, Zarr, Icechunk), PHIDP/KDP processing, melting-layer detection, entropy/stratiform classification, microphysical retrievals, and QVP/CFTD computations.
- `radarmet.py` — Auxiliary radar meteorology helpers, colormaps, and plotting utilities (`balance-rgb.txt` provides color data).
- `environment.yml` — Conda environment specification.

### Data Acquisition, Database Building & Preprocessing
- `build_radar_database/` — Shell and Python scripts (`build_*.sh`, `concat_*_data_to_daily.py`, `reorder_in_new_folder.sh`) for organizing and merging raw DWD, BoXPol, and DMI radar files into daily files.
- `iris_to_nc/` — Notebooks and examples for converting IRIS radar files to NetCDF.
- `ERA5_download_*.py`, `download_ERA5_*.sh`, `copy_era5_cas_data_for_icon.sh` — Download and prepare ERA5 pressure-level and single-level data.
- `download_wyoming_soundings.py` — Download atmospheric soundings from the University of Wyoming archive.
- `preprocess_EURADCLIM_files_to_netcdf.py`, `preprocess_RADOLAN_files_to_netcdf.py`, `preprocess_gridded_datasets.py` — Preprocess, merge, regrid, and accumulate gridded precipitation datasets.
- `archive_turkey_data.sh`, `link_*.sh` — Helper scripts for archiving and symlinking selected datasets and EMVORADO outputs.

### Calibration, Corrections & QVP / ICON-EMVORADO Processing
- `correct_rhohv.py` (+ `run_correct_rhohv*.sh`) — Noise correction for correlation coefficient (`RHOHV`).
- `calibrate_zdr.py`, `calibrate_zdr_WRtest.py` (+ `run_calibrate_zdr*.sh`) — Differential reflectivity (`ZDR`) offset calibration.
- `compute_qvps_new.py` (+ `run_compute_qvps*.sh`) — Unified DWD/DMI workflow for melting-layer detection, entropy classification, temperature matching, and QVP generation.
- `generate_icon_volumes.py` (+ `run_generate_icon_volumes_parallel.sh`) — Regrid ICON model variables onto radar volume coordinates for microphysical calculations.
- `compute_qvps_new_emvorado.py` (+ `run_compute_qvps_emvorado*.sh`) — Compute melting-layer detection, entropy, and QVPs for ICON-EMVORADO simulations.
- `convert_sklearn_pickle_model_to_onnx.py` — Convert legacy scikit-learn pickle models to ONNX.

### Analysis & Visualization
- `CFTDs.py` — Compute and plot Contoured Frequency by Temperature Diagrams (CFTDs) and microphysical retrieval statistics.
- `calculate_riming.py` — Riming estimation from processed QVP datasets.
- `compare_calibration_attenuation_adjacent_radars.py` — Intercomparison of calibration and attenuation corrections across adjacent radars.
- `emvorado_results_test.py` — Evaluation and comparison of ICON-EMVORADO simulations against radar observations.
- `gridded_dataset_intercomparison.py`, `trend_analysis.py` — Multi-scale precipitation dataset comparisons and trend analysis.
- `plot_qvps_interactive.py`, `plot_qvps_interactive_bokeh.py` — Interactive QVP viewers (Matplotlib and Bokeh backends).
- `plot_ppis_interactive_bokeh.py`, `visualize_ppi.py` — Interactive PPI viewers.
- `plot_ppis_qvps_etc.py`, `plot_radar_sites_and_bounding_boxes_iconemvorado.py`, `combine_plots.py`, `graphical_abstract_A04.py` — Publication/diagnostic figures and map/layout helpers.
- `test_compare_xband_cband_processing.py`, `test_icon_to_volume_regrid.py` — Targeted tests for X-/C-band processing and ICON volume regridding.

## Acknowledgments
This work was funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation): SFB 1502/1–2022—Projektnummer: 450058266.
