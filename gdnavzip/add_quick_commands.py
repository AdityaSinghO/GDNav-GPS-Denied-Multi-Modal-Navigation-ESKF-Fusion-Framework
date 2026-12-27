#!/usr/bin/env python3
"""Add quick commands docstring to demo_san.py"""

import sys

# Read the current file
with open('scripts/demo_san.py', 'r') as f:
    content = f.read()

# Find where 'from __future__ import annotations' starts
idx = content.find('from __future__ import annotations')
if idx < 0:
    print('ERROR: Could not find insertion point')
    sys.exit(1)

# New header with quick commands
new_header = """#!/usr/bin/env python3
"""
Scene Aided Navigation (SAN) Demonstration Script.

Run SAN on UAV-VisLoc dataset photos to estimate position by matching
drone camera views against reference satellite imagery.

Includes adaptive retry: if localization rate is below --min-success-rate,
automatically retries with more heading hypotheses and full-resolution
(--reduce 1) photos.

Dataset root: C:\\Downloads\\Programming\\Datasets\\UAV_VisLoc_dataset
DEM directory: C:\\Downloads\\Programming\\Datasets\\DEM

QUICK COMMANDS (copy-paste from C:\\Downloads\\Programming\\Projects\\gdnav):

  # 1. Verify CUDA is available
  python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"

  # 2. Site 03 - best accuracy (65% success, 4.0 m median error)
  python scripts/demo_san.py --site 03 --matcher lightglue --device cuda --out results --n-eval 40 --reduce 1

  # 3. Site 04 - high success rate (77.5% success, 9.7 m median error)
  python scripts/demo_san.py --site 04 --matcher lightglue --device cuda --out results --n-eval 40 --reduce 1

  # 4. Site 11 - high success rate (77.5% success, 10.0 m median error)
  python scripts/demo_san.py --site 11 --matcher lightglue --device cuda --out results --n-eval 40 --reduce 1

  # 5. All 11 sites (complete evaluation, ~10-20 minutes on CUDA)
  python scripts/demo_san.py --all-sites --matcher lightglue --device cuda --out results --n-eval 40 --reduce 1

  # 6. Quick test with SIFT (CPU-only, lower accuracy)
  python scripts/demo_san.py --site 03 --matcher sift --out results --n-eval 10 --reduce 2

  # 7. Force full-resolution + many headings from the start
  python scripts/demo_san.py --site 01 --matcher lightglue --device cuda --reduce 1 --headings 24 --out results

Output files per site (in --out directory):
  - visloc_siteXX_san.md   Markdown report (for faculty proposal / DRDO submission)
  - visloc_siteXX_san.png  Error distribution + fix locations on satellite map
  - cache/                 Resampled satellite map (reused across runs for speed)

Typical results with LightGlue + CUDA:
  Site 03: 65% success, 4.0 m median error
  Site 04: 77.5% success, 9.7 m median error
  Site 11: 77.5% success, 10.0 m median error
  Site 01: 20% success, 13.9 m median error (harder site)

All accepted fixes have zero wrong fixes (< 60 m error threshold>.
"""

# Replace: keep everything from 'from __future__' onwards
rest_start = idx
new_content = new_header + content[rest_start:]

# Write the file
with open('scripts/demo_san.py', 'w') as f:
    f.write(new_content)

print('Successfully updated scripts/demo_san.py with quick commands docstring')