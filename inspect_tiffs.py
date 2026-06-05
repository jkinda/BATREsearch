import tifffile
import numpy as np
import os

files = [
    "data/nrel_battery_microstructures/graphite-5-cal-blackisporepluscbd.tif",
    "data/nrel_battery_microstructures/nmc-1-cal-blackisporepluscbd.tif",
    "data/nrel_battery_microstructures/nmc-1-cal_generatedCBD_bridge.tif",
    "data/nrel_battery_microstructures/nmc-1-cal_generatedCBD_Energy_w0.001.tif",
    "data/nrel_battery_microstructures/nmc-1-cal_generatedCBD_Energy_w0.999.tif",
    "data/Toda NMC532 398 x 398 x 398 mm3/nmc-1-cal-withcbd-w001-binarized.tif",
    "data/Toda NMC532 398 x 398 x 398 mm3/nmc-1-cal-withcbd-w099-binarized.tif",
    "data/Toda NMC532 398 x 398 x 398 mm3/nmc-1-uncal-withcbd-w001-binarized.tif",
    "data/Toda NMC532 398 x 398 x 398 mm3/nmc-1-uncal-withcbd-w099-binarized.tif",
    "data/Toda NMC532 398 x 398 x 398 mm3/nmc-2-uncal-withcbd-w001-binarized.tif",
    "data/Toda NMC532 398 x 398 x 398 mm3/nmc-2-uncal-withcbd-w099-binarized.tif",
    "data/Toda NMC532 398 x 398 x 398 mm3/nmc-1-cal-blackisporepluscbd.tif",
    "data/Toda NMC532 398 x 398 x 398 mm3/nmc-1-uncal-blackisporepluscbd.tif",
    "data/Toda NMC532 398 x 398 x 398 mm3/nmc-2-uncal-blackisporepluscbd.tif",
]

BASE = r"C:\Users\Ce pc\Desktop\RECHERCHE_ESI\COMPOSITES"

sep = "=" * 72

for rel_path in files:
    full_path = os.path.join(BASE, rel_path)
    print(sep)
    print(f"FILE : {rel_path}")
    if not os.path.exists(full_path):
        print("  *** FILE NOT FOUND ***")
        continue
    try:
        arr = tifffile.imread(full_path)
        shape  = arr.shape
        dtype  = arr.dtype
        unique_vals = np.unique(arr)
        n_unique   = len(unique_vals)

        print(f"  Shape        : {shape}")
        print(f"  Dtype        : {dtype}")
        print(f"  Unique values: {unique_vals}  (n={n_unique})")

        total_voxels = arr.size

        # Phase fractions for files with 2 or 3 unique values
        # (ignore trivially single-value arrays)
        if 2 <= n_unique <= 4:
            print(f"  Phase fractions (total voxels = {total_voxels:,}):")
            for v in unique_vals:
                count = int(np.sum(arr == v))
                frac  = count / total_voxels
                print(f"    value={v:>6}  count={count:>12,}  fraction={frac:.6f}  ({frac*100:.3f}%)")

    except Exception as e:
        print(f"  *** ERROR reading file: {e} ***")

print(sep)
print("Done.")
