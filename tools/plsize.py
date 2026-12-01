"""What a placement's experts take in GPU memory, in GiB as ink2.sh's place_pick counts them.
   python3 plsize.py PLACEMENT.json ...        SF6=1: with 6-bit scale codes for the NVFP4 layers (ink2/sf6.py: an NVFP4
   expert takes 17,418,240 bytes instead of 17,915,904, and the layers share scale bytes for the largest NVFP4 hot set)
   LAYOUT=native (NVFP4 layers 0-39, MXFP8 40-47) | nvfp4"""
import json
import os
import sys

NV, NV6, MX, SC = 17915904, 17418240, 32845824, 1990656
sf6 = os.environ.get("SF6", "0") == "1"
layout = os.environ.get("LAYOUT", "native")
for path in sys.argv[1:]:
    hot = {int(l): int(h) for l, h in json.load(open(path))["hot"].items()}
    nv = [h for l, h in hot.items() if layout == "nvfp4" or l < 40]
    mx = [h for l, h in hot.items() if not (layout == "nvfp4" or l < 40)]
    shared = max([h for h in nv if 0 < h < 384] + [0]) * SC if sf6 else 0
    size = sum(nv) * (NV6 if sf6 else NV) + sum(mx) * MX + shared
    print(f"{size / 2 ** 30:.2f} GiB  {os.path.basename(path)}: {sum(nv)} NVFP4 + {sum(mx)} MXFP8 experts, largest NVFP4 "
          f"hot set {max(nv + [0])}" + (f", shared scale bytes {shared / 2 ** 30:.2f} GiB" if sf6 else ""))
