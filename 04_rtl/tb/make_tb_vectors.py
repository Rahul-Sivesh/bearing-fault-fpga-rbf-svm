"""
Convert step 4 expected-output text files into packed hex files for the Verilog testbenches.
Usage:  python3 make_tb_vectors.py <step4 rtl dir>
Reads  tv_test_expected.txt / tv_unseen_expected.txt
       (columns: idx label out class max_k votes0..3 dec0..5)
Writes tv_test_exp.mem / tv_unseen_exp.mem, one 328-bit word per window (82 hex digits):
  [327:324] out  [323:320] class  [319:304] max_k
  [303:300] v0 [299:296] v1 [295:292] v2 [291:288] v3
  [287:240] dec0 [239:192] dec1 [191:144] dec2 [143:96] dec3 [95:48] dec4 [47:0] dec5
"""
import os, sys

d = sys.argv[1] if len(sys.argv) > 1 else "."
for tag in ("test", "unseen"):
    src = os.path.join(d, f"tv_{tag}_expected.txt")
    out = os.path.join(d, f"tv_{tag}_exp.mem")
    n = 0
    with open(src) as f, open(out, "w") as g:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            v = [int(x) for x in line.split()]
            _, _, o, c, mk, v0, v1, v2, v3, *dec = v
            assert len(dec) == 6
            w = o & 0xF
            for x, bits in [(c, 4), (mk, 16), (v0, 4), (v1, 4), (v2, 4), (v3, 4)]:
                w = (w << bits) | (x & ((1 << bits) - 1))
            for x in dec:
                assert -(1 << 47) <= x < (1 << 47), "decision value does not fit 48 bits"
                w = (w << 48) | (x & ((1 << 48) - 1))
            g.write(f"{w:082x}\n")
            n += 1
    print(f"{out}: {n} windows")
