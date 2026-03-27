#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SyncNetInstance — model wrapper for inference.

Modernized from joonson/syncnet_python:
  - Device-agnostic (CPU / CUDA / MPS)
  - Clean state_dict loading with key-mismatch diagnostics
  - Uses torchaudio instead of scipy for audio
  - Uses pathlib / modern cv2 APIs
"""

import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from .model import S


# ── Helpers ────────────────────────────────────────────────────────────────

def calc_pdist(feat1: torch.Tensor, feat2: torch.Tensor, vshift: int = 10) -> List[torch.Tensor]:
    """Pairwise L2 distance between audio and video features across time shifts."""
    win_size = vshift * 2 + 1
    feat2p = F.pad(feat2, (0, 0, vshift, vshift))
    dists = []
    for i in range(len(feat1)):
        dists.append(
            F.pairwise_distance(
                feat1[[i], :].repeat(win_size, 1),
                feat2p[i : i + win_size, :],
            )
        )
    return dists


@dataclass
class SyncResult:
    offset: int
    confidence: float
    min_dist: float
    dists: List[float]


# ── Main class ─────────────────────────────────────────────────────────────

class SyncNetInstance(torch.nn.Module):
    """
    Wraps the SyncNet model S for evaluation.

    Usage:
        inst = SyncNetInstance(device='cuda')
        inst.load_parameters('data/syncnet_v2.model')
        result = inst.evaluate(opt, videofile='path/to/clip.avi')
    """

    def __init__(
        self,
        num_layers_in_fc_layers: int = 1024,
        device: str = "auto",
    ):
        super().__init__()

        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = torch.device(device)
        self.__S__ = S(num_layers_in_fc_layers=num_layers_in_fc_layers).to(self.device)

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def load_parameters(self, path: str) -> None:
        """
        Load pretrained weights from syncnet_v2.model (or any compatible .model/.pt file).
        Handles DataParallel 'module.' prefixes and size mismatches gracefully.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        raw = torch.load(path, map_location="cpu", weights_only=False)

        # The original repo saved the full model object (not just state_dict)
        if isinstance(raw, torch.nn.Module):
            loaded_state = raw.state_dict()
        elif isinstance(raw, dict) and "state_dict" in raw:
            loaded_state = raw["state_dict"]
        else:
            loaded_state = raw

        # Strip DataParallel prefix
        loaded_state = {k.replace("module.", ""): v for k, v in loaded_state.items()}

        self_state = self.__S__.state_dict()
        matched, skipped = {}, []

        for name, param in loaded_state.items():
            if name not in self_state:
                skipped.append(f"  SKIP (not in model): {name}")
                continue
            if self_state[name].size() != param.size():
                skipped.append(
                    f"  SKIP (shape mismatch): {name} "
                    f"model={self_state[name].size()} loaded={param.size()}"
                )
                continue
            matched[name] = param

        self.__S__.load_state_dict(matched, strict=False)

        print(f"Loaded {len(matched)}/{len(self_state)} parameters from {path}")
        if skipped:
            print("Skipped parameters:")
            for s in skipped:
                print(s)

    # ------------------------------------------------------------------
    # Feature extraction helpers
    # ------------------------------------------------------------------

    def _load_audio_features(self, audiofile: Path, fps: float) -> torch.Tensor:
        """Load wav, compute mel-spectrogram, return (T, 1, 13, 20) tensor."""
        waveform, sr = torchaudio.load(str(audiofile))
        if waveform.shape[0] > 1:
            waveform = waveform.mean(0, keepdim=True)

        # Resample to 16 kHz if needed
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)
        sr = 16000

        # Mel spectrogram matching original: 13 mels, 512 FFT, hop matching fps
        hop = int(round(sr / fps))
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=512,
            hop_length=hop,
            n_mels=13,
        )
        mel = mel_transform(waveform)  # (1, 13, T_frames)
        mel = torch.log(mel + 1e-6)
        mel = mel.squeeze(0).T  # (T_frames, 13)

        # Chunk into windows of 20 frames (matching original batch_size logic)
        feats = []
        for i in range(0, mel.shape[0] - 20, 1):
            feats.append(mel[i : i + 20, :])
        if not feats:
            raise ValueError("Audio too short to extract features")

        feats = torch.stack(feats)           # (N, 20, 13)
        feats = feats.unsqueeze(1)           # (N, 1, 20, 13)  → (N, C, H, W)
        return feats

    def _load_video_features(self, cropfile: Path) -> torch.Tensor:
        """Read face-crop AVI, return (T, 3, 5, 112, 112) tensor stacks."""
        cap = cv2.VideoCapture(str(cropfile))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (224, 224))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()

        if len(frames) < 5:
            raise ValueError(f"Video too short ({len(frames)} frames): {cropfile}")

        frames = np.stack(frames).astype(np.float32) / 255.0  # (T, H, W, 3)
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2)  # (T, 3, H, W)

        # Chunk into windows of 5 frames
        feats = []
        for i in range(0, len(frames) - 5, 1):
            feats.append(frames[i : i + 5])  # (5, 3, H, W)

        feats = torch.stack(feats)           # (N, 5, 3, H, W)
        feats = feats.permute(0, 2, 1, 3, 4) # (N, 3, 5, H, W)
        return feats

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self, opt, videofile: str) -> SyncResult:
        """
        Run sync evaluation on a preprocessed video+audio pair.

        Expects opt to have:
          opt.tmp_dir   - directory with extracted audio (audio.wav)
          opt.crop_dir  - directory with face-crop AVI files
          opt.batch_size
          opt.vshift
        """
        self.__S__.eval()

        t = time.time()
        videofile = Path(videofile)
        reference = videofile.stem

        # Audio
        audiofile = Path(opt.tmp_dir) / "audio.wav"
        fps = 25.0  # SyncNet was trained on 25fps

        aud_feat = self._load_audio_features(audiofile, fps)

        # Video — use the first crop track
        crop_dir = Path(opt.crop_dir) / reference
        crop_files = sorted(crop_dir.glob("*.avi"))
        if not crop_files:
            raise FileNotFoundError(f"No crop AVI files found in {crop_dir}")

        vid_feat = self._load_video_features(crop_files[0])

        # Align lengths
        min_len = min(len(aud_feat), len(vid_feat))
        aud_feat = aud_feat[:min_len]
        vid_feat = vid_feat[:min_len]

        # Run through model in batches
        aud_out, vid_out = [], []
        for i in range(0, min_len, opt.batch_size):
            a = aud_feat[i : i + opt.batch_size].to(self.device)
            v = vid_feat[i : i + opt.batch_size].to(self.device)
            aud_out.append(self.__S__.forward_aud(a).cpu())
            vid_out.append(self.__S__.forward_lip(v).cpu())

        aud_out = torch.cat(aud_out, dim=0)
        vid_out = torch.cat(vid_out, dim=0)

        # L2 normalize
        aud_out = F.normalize(aud_out, p=2, dim=1)
        vid_out = F.normalize(vid_out, p=2, dim=1)

        dists = calc_pdist(vid_out, aud_out, vshift=opt.vshift)
        mdist = torch.mean(torch.stack(dists, dim=1), dim=1)

        minval, minidx = torch.min(mdist, dim=0)
        offset = int(opt.vshift) - int(minidx)
        conf = torch.median(mdist) - minval

        dists_np = [float(d[int(minidx)]) for d in dists]

        print(
            f"AV offset: {offset:+d} frames | "
            f"Confidence: {float(conf):.4f} | "
            f"Min dist: {float(minval):.4f} | "
            f"Elapsed: {time.time() - t:.1f}s"
        )

        return SyncResult(
            offset=offset,
            confidence=float(conf),
            min_dist=float(minval),
            dists=dists_np,
        )

    # ------------------------------------------------------------------
    # Feature extraction (for demo_feature usage)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def extract_feature(self, opt, videofile: str) -> dict:
        """Extract and return audio + video embeddings."""
        self.__S__.eval()

        videofile = Path(videofile)
        audiofile = Path(opt.tmp_dir) / "audio.wav"
        fps = 25.0

        aud_feat = self._load_audio_features(audiofile, fps)
        vid_feat = self._load_video_features(videofile)
        min_len = min(len(aud_feat), len(vid_feat))

        aud_out, vid_out = [], []
        for i in range(0, min_len, opt.batch_size):
            a = aud_feat[i : i + opt.batch_size].to(self.device)
            v = vid_feat[i : i + opt.batch_size].to(self.device)
            aud_out.append(self.__S__.forward_aud(a).cpu())
            vid_out.append(self.__S__.forward_lip(v).cpu())

        return {
            "audio": torch.cat(aud_out, dim=0),
            "video": torch.cat(vid_out, dim=0),
        }
