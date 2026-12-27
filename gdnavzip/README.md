# GDNav — GPS-Denied Multi-Modal Navigation & ESKF Fusion Framework

A modular Python simulation, evaluation, and fusion framework for **GPS-denied navigation**, developed as an **independent proof-of-concept / prototype** addressing **Problem 8 (Scene-Aided Navigation)** from the **DRDO Industry Academia – Centres of Excellence (DIA-CoE)** research problem list. It combines Error-State Kalman Filtering (ESKF), Terrain-Aided Navigation (TAN), Scene-Aided Navigation (SAN), and visual localization (`visloc`) with synthetic, degraded, and real-run evaluation pipelines.

## Overview

`gdnav` is structured around a core `gdnav` package (`src/gdnav`), CLI/experiment runners (`scripts/`), utility and verification scripts at the repository root, and a `pytest` test suite (`tests/`) targeting Python 3.13. Rather than relying on a single navigation modality, the codebase separates world/DEM modeling, sensor degradation, INS/ESKF propagation, terrain matching, visual localization, and multi-sensor fusion so each stage can be tested and benchmarked independently.

This repository serves as an open-source technical prototype exploring GPS-denied navigation architectures (specifically matching live scene observations against reference maps/terrain to bound inertial drift) prior to any formal institutional or hardware-in-the-loop (HIL) validation.

## Repository Structure

* **Root utilities & checks:** `add_qc.py`, `add_quick_commands.py`, `fix_kgrid.py`, `stitch_satellite.py`, `verify_changes.py`, `verify_phase1.py`

* **Core library (`src/gdnav/`):**

  * **State estimation & fusion:** `eskf.py`, `ign.py`, `pipeline.py`, `realrun.py`

  * **Aided navigation & localization:** `san.py`, `tan.py`, `visloc.py`, `visloc_eval.py`, `mock_visloc.py`

  * **Environment, sensors & simulation:** `dem.py`, `geo.py`, `world.py`, `sim.py`, `synth.py`, `degrade.py`, `sensor_config.py`

* **Experiments & scripts (`scripts/`):** `run_demo.py`, `demo_san.py`, `demo_san_fusion.py`, `run_ign_fusion.py`, `run_real_fusion.py`, `eval_all_sites.py`, `eval_san_visloc.py`, `sensor_config_study.py`, `sensor_design_table.py`, `debug_visloc_match.py`, `fetch_dem.py`, `inspect_dataset.py`, `contact_sheet.py`

* **Tests (`tests/`):** `test_geo_dem.py`, `test_ins_eskf.py`, `test_pipeline.py`, `test_realrun.py`, `test_san.py`, `test_sensor_config.py`, `test_tan.py`, `test_visloc.py`

## Key Capabilities

* **Error-State Kalman Filter (ESKF) & IGN Fusion:** Propagates inertial navigation state errors and fuses aiding updates via `eskf.py`, `ign.py`, and `pipeline.py`.

* **Scene & Terrain-Aided Navigation:** Implements `san.py`, `tan.py`, and `visloc.py` alongside `visloc_eval.py` and `mock_visloc.py` for localization experiments and ablations.

* **Synthetic & Degraded Sensor Modeling:** Generates synthetic scenes (`synth.py`, `world.py`, `sim.py`), DEM/geo utilities (`dem.py`, `geo.py`), sensor trade studies (`sensor_config.py`, `sensor_config_study.py`, `sensor_design_table.py`), and degradation profiles (`degrade.py`).

* **Multi-Site & Real-Run Evaluation:** Supports batch evaluation (`eval_all_sites.py`, `eval_san_visloc.py`), real-run fusion (`realrun.py`, `run_real_fusion.py`), and visual diagnostics (`contact_sheet.py`, `debug_visloc_match.py`).

## Quick Start

From the `gdnavzip/` project root (Python 3.13 environment):

```bash
# Run the test suite
pytest

# Run baseline & SAN/fusion demos
python scripts/run_demo.py
python scripts/demo_san.py
python scripts/demo_san_fusion.py

# Run IGN & real-run fusion workflows
python scripts/run_ign_fusion.py
python scripts/run_real_fusion.py

# Run multi-site & visual localization evaluations
python scripts/eval_all_sites.py
python scripts/eval_san_visloc.py
```

## Verification & Maintenance Notes

* Use `verify_phase1.py` and `verify_changes.py` for quick repository sanity checks alongside `pytest`.

* **Pre-publish cleanup:** The archive currently includes compiled bytecode (`__pycache__/*.pyc`) under `scripts/`, `src/gdnav/`, and `tests/`—add a `.gitignore` excluding `__pycache__/`, `*.py[cod]`, and `.pytest_cache/` before pushing to GitHub.

* **Packaging & docs to add:** A `pyproject.toml` / `requirements.txt` (so `gdnav` installs cleanly without `PYTHONPATH` hacks), a `LICENSE` file, and a brief note documenting input dataset paths and expected output artifacts for `fetch_dem.py` and `stitch_satellite.py`.

## Scope & Disclaimer

This is an **independent proof-of-concept / prototype** built in response to the publicly released **DRDO DIA-CoE Problem List (Problem 8 — Scene-Aided Navigation)**. It is not an official DRDO deliverable, nor is it affiliated with or endorsed by DRDO or ADE. All implementation is grounded in open-source software, standard navigation algorithms, and synthetic/publicly accessible data; verify dataset licensing, coordinate conventions, and hardware/sensor assumptions before adapting any module to operational or external benchmarks.