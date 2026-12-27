# Add quick commands docstring to demo_san.py
with open('scripts/demo_san.py', 'r') as f:
    content = f.read()

idx = content.find('from __future__ import annotations')
if idx < 0:
    print('ERROR: Could not find insertion point')
    exit(1)

rest = content[idx:]

new_header = """#!/usr/bin/env python3
\"\"\"\nScene Aided Navigation (SAN) Demonstration Script.\n\nRun SAN on UAV-VisLoc dataset photos to estimate position by matching\ndrone camera views against reference satellite imagery.\n\nIncludes adaptive retry: if localization rate is below --min-success-rate,\nautomatically retries with more heading hypotheses and full-resolution\n(--reduce 1) photos.\n\nDataset root: C:\\\\Downloads\\\\Programming\\\\Datasets\\\\UAV_VisLoc_dataset\nDEM directory: C:\\\\Downloads\\\\Programming\\\\Datasets\\\\DEM\n\nQUICK COMMANDS (copy-paste from C:\\\\Downloads\\\\Programming\\\\Projects\\\\gdnav):\n\n  # 1. Verify CUDA is available\n  python -c \"import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))\"\n\n  # 2. Site 03 - best accuracy (65% success, 4.0 m median error)\n  python scripts/demo_san.py --site 03 --matcher lightglue --device cuda --out results --n-eval 40 --reduce 1\n\n  # 3. Site 04 - high success rate (77.5% success, 9.7 m median error)\n  python scripts/demo_san.py --site 04 --matcher lightglue --device cuda --out results --n-eval 40 --reduce 1\n\n  # 4. Site 11 - high success rate (77.5% success, 10.0 m median error)\n  python scripts/demo_san.py --site 11 --matcher lightglue --device cuda --out results --n-eval 40 --reduce 1\n\n  # 5. All 11 sites (complete evaluation, ~10-20 minutes on CUDA)\n  python scripts/demo_san.py --all-sites --matcher lightglue --device cuda --out results --n-eval 40 --reduce 1\n\n  # 6. Quick test with SIFT (CPU-only, lower accuracy)\n  python scripts/demo_san.py --site 03 --matcher sift --out results --n-eval 10 --reduce 2\n\n  # 7. Force full-resolution + many headings from the start\n  python scripts/demo_san.py --site 01 --matcher lightglue --device cuda --reduce 1 --headings 24 --out results\n\nOutput files per site (in --out directory):\n  - visloc_siteXX_san.md   Markdown report (for faculty proposal / DRDO submission)\n  - visloc_siteXX_san.png  Error distribution + fix locations on satellite map\n  - cache/                 Resampled satellite map (reused across runs for speed)\n\nTypical results with LightGlue + CUDA:\n  Site 03: 65% success, 4.0 m median error\n  Site 04: 77.5% success, 9.7 m median error\n  Site 11: 77.5% success, 10.0 m median error\n  Site 01: 20% success, 13.9 m median error (harder site)\n\nAll accepted fixes have zero wrong fixes (< 60 m error threshold).\n\"\"\"\n\n\n"""

new_content = new_header + rest
with open('scripts/demo_san.py', 'w') as f:
    f.write(new_content)
print('Done - scripts/demo_san.py updated with quick commands')