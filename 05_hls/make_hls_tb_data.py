"""Make the C-simulation data files from step 1's features.npz.
Usage: python3 make_hls_tb_data.py features.npz   ->  tb_windows.bin (int16 Q8.8, 2048 per window) + tb_meta.txt
"""
import sys, numpy as np
d = np.load(sys.argv[1] if len(sys.argv) > 1 else "features.npz")
d["X_q88"].astype("<i2").tofile("tb_windows.bin")
with open("tb_meta.txt", "w") as f:
    for r, l, c, ld in zip(d["rpm"], d["y"], d["rec"], d["load"]):
        f.write(f"{r} {l} {c} {ld}\n")
print("wrote tb_windows.bin and tb_meta.txt:", len(d["y"]), "windows")
