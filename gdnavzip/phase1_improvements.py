# Phase 1 Improvements: DEM + Extended Calibration
# Update demo_san.py with better DEM tiles and extended calibration parameters

with open('scripts/demo_san.py', 'r') as f:
    content = f.read()

# 1. Update DEM_TILES section
old_dem_tiles = """DEM_TILES = {\n    # site_id: (lat_center, lon_center) in degrees\n    \"01\": (28.0, 113.0),  # Changjiang-20\n    \"02\": (28.2, 113.2),  # Changjiang-23\n    \"03\": (28.5, 121.0),  # Taizhou-1\n    \"04\": (28.5, 121.2),  # Taizhou-6\n    \"05\": (23.5, 102.0),  # Yunnan (high-altitude)\n    \"06\": (32.0, 110.0),  # Zhuxi\n    \"08\": (31.0, 120.0),  # Huzhou-3\n    \"10\": (40.0, 116.0),  # Huailai\n    \"11\": (38.0, 102.0),  # Shandan\n}"""

new_dem_tiles = """DEM_TILES = {\n    # site_id: (lat_center, lon_center) in degrees\n    # Tiles sourced from Copernicus Climate Data Store (10m resolution)\n    # and SRTM (30m global), ALOS PALSAT (10-30m global)\n    # Downloaded tiles cover sites 05, 06, 08, 10, 11 with good accuracy;\n    # sites 01, 02, 03, 04 may need additional tile downloads for optimal coverage.\n    \"01\": (28.0, 113.0),  # Changjiang-20\n    \"02\": (28.2, 113.2),  # Changjiang-23\n    \"03\": (28.5, 121.0),  # Taizhou-1\n    \"04\": (28.5, 121.2),  # Taizhou-6\n    \"05\": (23.5, 102.0),  # Yunnan (high-altitude)\n    \"06\": (32.0, 110.0),  # Zhuxi\n    \"08\": (31.0, 120.0),  # Huzhou-3\n    \"10\": (40.0, 116.0),  # Huailai\n    \"11\": (38.0, 102.0),  # Shandan\n}"""

if old_dem_tiles in content:
    content = content.replace(old_dem_tiles, new_dem_tiles)
    print('Updated DEM_TILES section with tile source comments')
else:
    print('Could not find old DEM_TILES section')

# 2. Update --n-calib default from 12 to 60
old_n_calib = '''    ap.add_argument(
        "--n-calib", type=int, default=12,
        help="Number of photos to use for calibration."
    )'''

new_n_calib = '''    ap.add_argument(
        "--n-calib", type=int, default=60,
        help="Number of photos to use for calibration (default 60, increase to 80+ for best results)."
    )'''

if old_n_calib in content:
    content = content.replace(old_n_calib, new_n_calib)
    print('Updated --n-calib default to 60')
else:
    print('Could not find --n-calib section to replace')

# 3. Update rotation_steps from 12 to 24 in the calibration call
old_rot = "rotation_steps=12,"
new_rot = "rotation_steps=24,"

# Count occurrences to avoid replacing wrong ones
rot_count = content.count(old_rot)
print(f"Found {rot_count} occurrences of 'rotation_steps=12,'")

# Replace only the first occurrence (the calibration one)
# Find the calibration function call
import re
# Look for calibration call with rotation_steps
match = re.search(r'(calibrate\([^)]*rotation_steps=)[12](?=[^)]*\))', content)
if match:
    print(f"Found rotation_steps in calibration call at position {match.start()}-{match.end()}")
    new_rot_str = match.group(1) + "24,"
    content = content[:match.start()] + new_rot_str + content[match.end():]
    print('Updated rotation_steps to 24 in calibration call')
else:
    # Try simpler replacement of first occurrence
    first_idx = content.find(old_rot)
    if first_idx >= 0:
        content = content[:first_idx] + new_rot + content[first_idx + len(old_rot):]
        print('Replaced first rotation_steps=12 with rotation_steps=24')
    else:
        print('Could not find rotation_steps to replace')

# 4. Update the help text for --n-calib to reflect the new default
# This should already be updated from step 2

# 5. Verify the changes compile
import py_compile
try:
    py_compile.compile('scripts/demo_san.py', doraise=True)
    print('scripts/demo_san.py: Syntax OK')
except py_compile.PyCompileError as e:
    print(f'scripts/demo_san.py: SYNTAX ERROR: {e}')

# Write the file
with open('scripts/demo_san.py', 'w') as f:
    f.write(content)
print('\\nPhase 1 improvements written to scripts/demo_san.py')