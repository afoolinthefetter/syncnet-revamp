#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_syncnet.py — Run SyncNet AV offset evaluation.

Requires run_pipeline.py to have been run first to produce face crop AVIs.

Usage:
    python run_syncnet.py \\
        --videofile /path/to/video.mp4 \\
        --reference my_video \\
        --data_dir /path/to/output \\
        --initial_model data/syncnet_v2.model
"""

import argparse
import pickle
from pathlib import Path

from syncnet import SyncNetInstance


def parse_args():
    p = argparse.ArgumentParser(description="SyncNet AV sync evaluation")
    p.add_argument("--initial_model", type=str, default="data/syncnet_v2.model")
    p.add_argument("--batch_size",    type=int, default=20)
    p.add_argument("--vshift",        type=int, default=15)
    p.add_argument("--data_dir",      type=str, default="data/work")
    p.add_argument("--videofile",     type=str, default="")
    p.add_argument("--reference",     type=str, default="")
    p.add_argument("--device",        type=str, default="auto")
    return p.parse_args()


def main():
    opt = parse_args()

    data_dir = Path(opt.data_dir)
    opt.avi_dir  = str(data_dir / "pyavi")
    opt.tmp_dir  = str(data_dir / "pytmp")
    opt.work_dir = str(data_dir / "pywork")
    opt.crop_dir = str(data_dir / "pycrop")

    # Load model
    s = SyncNetInstance(device=opt.device)
    s.load_parameters(opt.initial_model)
    print(f"Model {opt.initial_model} loaded.")

    # Load tracks produced by run_pipeline.py
    crops_path = Path(opt.work_dir) / opt.reference / "crops.pckl"
    if not crops_path.exists():
        print(f"No crops found at {crops_path}. Run run_pipeline.py first.")
        return

    with open(crops_path, "rb") as f:
        crop_files = pickle.load(f)

    print(f"Found {len(crop_files)} track(s)")

    offsets, confs, dists_list = [], [], []
    for i, cropfile in enumerate(crop_files):
        print(f"\n── Track {i}: {cropfile}")
        try:
            result = s.evaluate(opt, videofile=cropfile)
            offsets.append(result.offset)
            confs.append(result.confidence)
            dists_list.append(result.min_dist)
        except Exception as e:
            print(f"  Error evaluating track {i}: {e}")

    # Save results
    out_dir = Path(opt.work_dir) / opt.reference
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "offsets.txt", "w") as f:
        for i, (o, c, d) in enumerate(zip(offsets, confs, dists_list)):
            f.write(f"Track {i:03d}: offset={o:+d}  confidence={c:.4f}  min_dist={d:.4f}\n")

    print(f"\nResults saved → {out_dir / 'offsets.txt'}")

    if offsets:
        best_idx = confs.index(max(confs))
        print(f"\nBest track ({best_idx}): offset={offsets[best_idx]:+d} frames  "
              f"confidence={confs[best_idx]:.4f}")


if __name__ == "__main__":
    main()
