"""Translate the official SwiftF0 ONNX graph into our native .pth checkpoint.

The ONNX graph computes three fixed STFT stages with cos/sin index arithmetic and
sparse mel scatter tables. That math is reimplemented in C++ (src/models/swiftf0.cpp);
this script only extracts the data tables (windows, mel scatter indices/values, the
log-frequency bin grid) and the CNN weights, preserving their ONNX tensor names for
the conv stack. Run once against the pinned upstream model.onnx; the output .pth is
what rvc loads at runtime. Nothing here runs in the shipped binary.

Usage:
  python swiftf0_onnx_to_pth.py <model.onnx> <out.pth>
"""
import sys

import numpy as np
import onnx
import torch


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    model = onnx.load(src)
    init = {t.name: onnx.numpy_helper.to_array(t) for t in model.graph.initializer}

    out = {}
    # Windows: hann1 [1024] (stage 1), hann2 [2048] (stage 2), hann3 [512] (stage 3).
    out["hann1"] = torch.from_numpy(np.ascontiguousarray(init["v41"], dtype=np.float32))
    out["hann2"] = torch.from_numpy(np.ascontiguousarray(init["v161"], dtype=np.float32))
    out["hann3"] = torch.from_numpy(np.ascontiguousarray(init["v262"], dtype=np.float32))
    # Sparse mel projections: scatter indices into row-major [128, n_freqs], values.
    out["mel1_idx"] = torch.from_numpy(np.ascontiguousarray(init["v123"].astype(np.int64)))
    out["mel1_val"] = torch.from_numpy(np.ascontiguousarray(init["v124"], dtype=np.float32))
    out["mel2_idx"] = torch.from_numpy(np.ascontiguousarray(init["v241"].astype(np.int64)))
    out["mel2_val"] = torch.from_numpy(np.ascontiguousarray(init["v242"], dtype=np.float32))
    out["mel3_idx"] = torch.from_numpy(np.ascontiguousarray(init["v342"].astype(np.int64)))
    out["mel3_val"] = torch.from_numpy(np.ascontiguousarray(init["v343"], dtype=np.float32))
    # Log-frequency grid (95 bins, 46.875..2093.75 Hz) and its log (softmax head math uses
    # the logs directly). Stored as float64 logs to match the graph's Log output precision.
    bins = init["v438"].astype(np.float64)
    out["bins"] = torch.from_numpy(bins)
    out["logbins"] = torch.from_numpy(bins.copy())  # placeholder, replaced below
    out["logbins"] = torch.from_numpy(np.log(bins))
    # CNN weights: take every initializer consumed by a Conv node, so a renamed or added
    # layer upstream is picked up automatically (a hand-written prefix filter previously
    # dropped the v402/v403/v406/v407 block, which the C++ loader then reported as missing).
    conv_params = {
        inp
        for node in model.graph.node
        if node.op_type == "Conv"
        for inp in node.input
        if inp in init
    }
    for name in sorted(conv_params):
        arr = init[name]
        if arr.dtype == np.float32:
            out[name] = torch.from_numpy(np.ascontiguousarray(arr))
    torch.save(out, dst)
    print(f"wrote {dst}: {len(out)} tensors")


if __name__ == "__main__":
    main()
