#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_pipeline.py — Video preprocessing pipeline for SyncNet.

Modernized from joonson/syncnet_python:
  - Uses scenedetect >= 0.6 API (fixes tuple assignment bug)
  - Device-agnostic face detection
  - torchaudio for audio extraction
  - Python 3 pathlib throughout
  - No more Python 2 prints

Usage:
    python run_pipeline.py \\
        --videofile /path/to/video.mp4 \\
        --reference my_video \\
        --data_dir /path/to/output
"""

import argparse
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch

# ── CLI ────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="SyncNet preprocessing pipeline")
    p.add_argument("--videofile",   type=str, required=True)
    p.add_argument("--reference",   type=str, required=True)
    p.add_argument("--data_dir",    type=str, default="data/work")
    p.add_argument("--facedet_scale", type=float, default=0.25)
    p.add_argument("--crop_scale",    type=float, default=0.40)
    p.add_argument("--min_track",     type=int,   default=50)
    p.add_argument("--frame_rate",    type=int,   default=25)
    p.add_argument("--num_failed_det", type=int,  default=25)
    p.add_argument("--min_face_size",  type=int,  default=100)
    p.add_argument("--s3fd_weights",   type=str,  default="data/sfd_face.pth")
    p.add_argument("--device",         type=str,  default="auto")
    return p.parse_args()


# ── Scene detection ────────────────────────────────────────────────────────

def scene_detect(opt) -> List[Tuple[int, int]]:
    """
    Detect scene cuts using PySceneDetect >= 0.6.
    Returns list of (start_frame, end_frame) tuples.
    """
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector

    video = open_video(str(opt.videofile))
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector())
    scene_manager.detect_scenes(video)
    scenes = scene_manager.get_scene_list()

    scene_list = []
    for scene in scenes:
        start = scene[0].get_frames()
        end   = scene[1].get_frames()
        scene_list.append((start, end))

    if not scene_list:
        # No cuts: treat whole video as one scene
        cap = cv2.VideoCapture(str(opt.videofile))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        scene_list = [(0, total)]

    print(f"Detected {len(scene_list)} scene(s)")
    return scene_list


# ── Face tracking ──────────────────────────────────────────────────────────

def bb_intersection_over_union(boxA, boxB) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / float(areaA + areaB - inter)


def track_shot(opt, scenefaces: List) -> List[dict]:
    """Link per-frame detections into continuous face tracks."""
    iou_thresh = 0.5
    tracks = []
    while scenefaces:
        track = scenefaces.pop(0)
        scenefaces_new = []
        for det in scenefaces:
            if det["frame"] - track[-1]["frame"] <= opt.num_failed_det:
                iou = bb_intersection_over_union(det["bbox"], track[-1]["bbox"])
                if iou > iou_thresh:
                    track.append(det)
                    continue
            scenefaces_new.append(det)
        scenefaces = scenefaces_new
        if len(track) > opt.min_track:
            framenum = [d["frame"] for d in track]
            bboxes   = [d["bbox"]  for d in track]
            tracks.append({"frame": framenum, "bbox": bboxes})
    return tracks


def detect_faces_in_scene(opt, detector, scene: Tuple[int, int]) -> List:
    """Run face detection on every frame in a scene."""
    cap = cv2.VideoCapture(str(opt.videofile))
    cap.set(cv2.CAP_PROP_POS_FRAMES, scene[0])
    dets = []
    for frame_idx in range(scene[0], scene[1]):
        ret, frame = cap.read()
        if not ret:
            break
        image_np = cv2.resize(
            frame,
            (0, 0),
            fx=opt.facedet_scale,
            fy=opt.facedet_scale,
        )
        faces = detector.detect_faces(image_np)
        for face in faces:
            x1, y1, x2, y2, score = face
            if score < 0.5:
                continue
            # Scale back to original resolution
            scale = 1.0 / opt.facedet_scale
            bbox = [x1 * scale, y1 * scale, x2 * scale, y2 * scale]
            w = bbox[2] - bbox[0]
            if w < opt.min_face_size:
                continue
            dets.append({"frame": frame_idx, "bbox": bbox, "conf": score})
    cap.release()
    return dets


# ── Crop + save face tracks ────────────────────────────────────────────────

def crop_track(opt, track: dict, track_id: int) -> str:
    """Crop face region from video and save as AVI."""
    cap = cv2.VideoCapture(str(opt.videofile))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    out_path = Path(opt.crop_dir) / opt.reference / f"{track_id:05d}.avi"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = None

    for frame_num, bbox in zip(track["frame"], track["bbox"]):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if not ret:
            continue

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        # Add crop margin
        dw = opt.crop_scale * bw
        dh = opt.crop_scale * bh
        x1 = max(0, int(x1 - dw))
        y1 = max(0, int(y1 - dh))
        x2 = min(w, int(x2 + dw))
        y2 = min(h, int(y2 + dh))

        crop = frame[y1:y2, x1:x2]
        crop = cv2.resize(crop, (224, 224))

        if out is None:
            out = cv2.VideoWriter(str(out_path), fourcc, fps, (224, 224))
        out.write(crop)

    if out:
        out.release()
    cap.release()
    return str(out_path)


# ── Audio extraction ───────────────────────────────────────────────────────

def extract_audio(opt) -> str:
    """Extract audio as 16kHz mono WAV using ffmpeg."""
    out_path = Path(opt.tmp_dir) / "audio.wav"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(opt.videofile),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio extraction failed:\n{result.stderr.decode()}"
        )
    print(f"Audio extracted → {out_path}")
    return str(out_path)


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    opt = parse_args()

    # Set up directories
    data_dir = Path(opt.data_dir)
    opt.avi_dir  = str(data_dir / "pyavi")
    opt.tmp_dir  = str(data_dir / "pytmp")
    opt.work_dir = str(data_dir / "pywork")
    opt.crop_dir = str(data_dir / "pycrop")

    for d in [opt.avi_dir, opt.tmp_dir, opt.work_dir, opt.crop_dir]:
        Path(d).mkdir(parents=True, exist_ok=True)

    # ── Step 1: scene detection ──────────────────────────────────────────
    scenes = scene_detect(opt)
    scene_path = Path(opt.work_dir) / opt.reference / "scene.pckl"
    scene_path.parent.mkdir(parents=True, exist_ok=True)
    with open(scene_path, "wb") as f:
        pickle.dump(scenes, f)

    # ── Step 2: audio extraction ─────────────────────────────────────────
    extract_audio(opt)

    # ── Step 3: face detection + tracking ────────────────────────────────
    from detectors import S3FDDetector
    detector = S3FDDetector(
        weights_path=opt.s3fd_weights,
        device=opt.device,
    )

    all_tracks = []
    for scene in scenes:
        dets = detect_faces_in_scene(opt, detector, scene)
        # Group detections by frame then track
        by_frame = {}
        for d in dets:
            by_frame.setdefault(d["frame"], []).append(d)
        # Flatten to list sorted by frame
        flat = []
        for frame_num in sorted(by_frame):
            flat.extend(by_frame[frame_num])
        tracks = track_shot(opt, flat)
        all_tracks.extend(tracks)

    tracks_path = Path(opt.work_dir) / opt.reference / "tracks.pckl"
    with open(tracks_path, "wb") as f:
        pickle.dump(all_tracks, f)
    print(f"Found {len(all_tracks)} face track(s)")

    # ── Step 4: crop and save face tracks ────────────────────────────────
    crop_paths = []
    for i, track in enumerate(all_tracks):
        path = crop_track(opt, track, i)
        crop_paths.append(path)
        print(f"  Track {i}: {len(track['frame'])} frames → {path}")

    crops_path = Path(opt.work_dir) / opt.reference / "crops.pckl"
    with open(crops_path, "wb") as f:
        pickle.dump(crop_paths, f)

    print(f"\nPipeline complete. Tracks saved to {opt.work_dir}/{opt.reference}/")


if __name__ == "__main__":
    main()
