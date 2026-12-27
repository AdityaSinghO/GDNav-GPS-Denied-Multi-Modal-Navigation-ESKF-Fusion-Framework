#!/usr/bin/env python3
import os

# Fix k-min and k-max in eval_san_visloc.py
path = 'scripts/eval_san_visloc.py'
with open(path, 'r') as f:
    content = f.read()

# Replace the whole line
old_kmin = '    ap.add_argument("--k-min", type=float, default=7.5e-5, help="smallest photo-GSD guess (m/px per metre of height)")'
new_kmin = '    ap.add_argument("--k-min", type=float, default=1e-5, help="smallest photo-GSD guess (m/px per metre of height)")'
old_kmax = '    ap.add_argument("--k-max", type=float, default=2.0e-3)'
new_kmax = '    ap.add_argument("--k-max", type=float, default=2.0e-3)'

# Actually the k-max was already changed from 2.5e-3 to 2.0e-3
# Let me just fix k-min
if old_kmin in content:
    content = content.replace(old_kmin, new_kmin)
    print(f"Replaced k-min in {path}")
else:
    print(f"Could not find k-min in {path}")
    # Try alternative
    old_kmin2 = '    ap.add_argument("--k-min", type=float, default=7.5e-5)'
    if old_kmin2 in content:
        content = content.replace(old_kmin2, new_kmin)
        print(f"Replaced k-min (alt) in {path}")
    else:
        print(f"Could not find k-min (alt) either. Available k-min variants:")
        for line in content.split('\\n'):
            if 'k-min' in line:
                print(f"  {repr(line)}")

if 'ap.add_argument("--k-max", type=float, default=2.5e-3)' in content:
    content = content.replace('ap.add_argument("--k-max", type=float, default=2.5e-3)', 
                              'ap.add_argument("--k-max", type=float, default=2.0e-3)')
    print(f"Replaced k-max in {path}")
else:
    print(f"k-max already updated or not found")

with open(path, 'w') as f:
    f.write(content)

print("Done")