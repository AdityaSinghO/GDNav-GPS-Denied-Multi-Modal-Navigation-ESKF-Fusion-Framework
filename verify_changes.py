#!/usr/bin/env python3
import os

print('=== Changes verification ===')
print()

files = {
    'scripts/debug_visloc_match.py': [
        ('rotations default to 12', 'rotations = args.rotations or 12' in open('scripts/debug_visloc_match.py').read()),
        ('CLAHE preprocessing', 'apply_clahe' in open('scripts/debug_visloc_match.py').read()),
        ('GSD range widened', '1e-5' in open('scripts/debug_visloc_match.py').read() and '2.0e-3' in open('scripts/debug_visloc_match.py').read()),
    ],
    'scripts/eval_san_visloc.py': [
        ('rotations default to 12', 'rotations = args.rotations or 12' in open('scripts/eval_san_visloc.py').read()),
        ('GSD range widened', '1e-5' in open('scripts/eval_san_visloc.py').read() and '2.0e-3' in open('scripts/eval_san_visloc.py').read()),
    ],
    'src/gdnav/visloc_eval.py': [
        ('rotation_steps default 12', 'rotation_steps: int = 12' in open('src/gdnav/visloc_eval.py').read()),
        ('DEFAULT_K_GRID widened', '1e-5' in open('src/gdnav/visloc_eval.py').read() and '2.0e-3' in open('src/gdnav/visloc_eval.py').read()),
    ],
    'src/gdnav/san.py': [
        ('max_scale_dev 0.2', 'max_scale_dev: float = 0.2' in open('src/gdnav/san.py').read()),
        ('max_rot_deg 25.0', 'max_rot_deg: float = 25.0' in open('src/gdnav/san.py').read()),
    ],
}

all_ok = True
for filepath, checks in files.items():
    print(f'--- {filepath} ---')
    for desc, ok in checks:
        status = 'OK' if ok else 'FAIL'
        if not ok:
            all_ok = False
        print(f'  {status}: {desc}')

print()
if all_ok:
    print('All checks passed!')
else:
    print('Some checks failed.')