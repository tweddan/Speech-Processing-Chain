from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import soundfile as sf
import webrtcvad

try:
    from scipy.signal import resample_poly
except Exception as e:
    resample_poly = None

import subprocess
import tempfile
from typing import Iterable, Optional

from scipy.signal import butter, sosfiltfilt  # you already depend on scipy for resample_poly

import tempfile
from pathlib import Path
import soundfile as sf
import numpy as np

_CLEARVOICE = None

def get_clearvoice(
    task: str = "speech_enhancement",
    model_names = ("MossFormer2_SE_48K",),
):
    global _CLEARVOICE
    if _CLEARVOICE is None:
        from clearvoice import ClearVoice
        _CLEARVOICE = ClearVoice(task=task, model_names=list(model_names))
    return _CLEARVOICE

def apply_clearvoice_file(
    x: np.ndarray,
    sr: int,
    task: str = "speech_enhancement",
    model_names = ("MossFormer2_SE_48K",),
):
    cv = get_clearvoice(task=task, model_names=model_names)   # <-- cached instance

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        in_path = td / "in.wav"
        out_path = td / "out.wav"

        sf.write(in_path, x, sr, subtype="PCM_16")

        out = cv(input_path=str(in_path), online_write=False)
        cv.write(out, output_path=str(out_path))

        y, sr2 = sf.read(out_path, always_2d=False)
        y = np.asarray(y, dtype=np.float32)
        if y.ndim == 2:
            y = y.mean(axis=1)

        if sr2 != sr:
            y = resample_to(y, sr_in=sr2, sr_out=sr)

        return y.astype(np.float32, copy=False)


def highpass_150hz(x: np.ndarray, sr: int, cutoff_hz: float = 150.0, order: int = 4) -> np.ndarray:
    """HPF on mono float32."""
    sos = butter(order, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32, copy=False)


def apply_deepfilternet_cli(
    x: np.ndarray,
    sr: int,
    *,
    deepfilter_bin: str = "deepFilter",
    extra_args: Optional[Iterable[str]] = None,
) -> np.ndarray:
    """
    Runs DeepFilterNet CLI on a single file via temp dirs using the same pattern you already use:
      deepFilter --noisy-dir <dir> --output-dir <dir> --no-suffix
    """
    extra_args = list(extra_args) if extra_args is not None else []

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        in_dir = td / "in"
        out_dir = td / "out"
        in_dir.mkdir()
        out_dir.mkdir()

        in_path = in_dir / "x.wav"
        out_path = out_dir / "x.wav"

        sf.write(in_path, x, sr, subtype="PCM_16")

        cmd = [
            deepfilter_bin,
            "--noisy-dir", str(in_dir),
            "--output-dir", str(out_dir),
            "--no-suffix",
            *extra_args,
        ]
        subprocess.run(cmd, check=True)

        y, sr2 = sf.read(out_path, always_2d=False)
        if sr2 != sr:
            # shouldn't happen, but guard anyway
            y = resample_to(to_mono_float32(y), sr_in=sr2, sr_out=sr)
        return to_mono_float32(y)


def to_mono_float32(x: np.ndarray) -> np.ndarray:
    """Return mono float32 in [-1, 1]."""
    x = np.asarray(x)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return x.astype(np.float32, copy=False)


def float_to_pcm16(x: np.ndarray) -> bytes:
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    return pcm.tobytes()


def frame_generator(x: np.ndarray, sr: int, frame_ms: int) -> list[tuple[int, int, bytes]]:
    frame_len = int(sr * frame_ms / 1000)
    if frame_len <= 0:
        raise ValueError("frame_ms too small")

    pcm = float_to_pcm16(x)
    frames = []
    for start in range(0, len(x) - frame_len + 1, frame_len):
        end = start + frame_len
        b0 = start * 2  # int16 bytes
        b1 = end * 2
        frames.append((start, end, pcm[b0:b1]))
    return frames


def vad_speech_mask(
    x: np.ndarray,
    sr: int,
    aggressiveness: int = 2,
    frame_ms: int = 30,
) -> np.ndarray:
    if sr not in (8000, 16000, 32000, 48000):
        raise ValueError(f"webrtcvad expects sr in 8/16/32/48k, got {sr}")
    if frame_ms not in (10, 20, 30):
        raise ValueError("frame_ms must be 10, 20, or 30")

    vad = webrtcvad.Vad(aggressiveness)
    frames = frame_generator(x, sr, frame_ms)

    mask = np.zeros(len(frames), dtype=bool)
    for i, (_, _, pcm_bytes) in enumerate(frames):
        mask[i] = vad.is_speech(pcm_bytes, sr)
    return mask


def find_speech_span_debounced(
    mask: np.ndarray,
    start_win: int = 12,
    start_need: int = 8,
    end_win: int = 12,
    end_need: int = 6,
) -> tuple[int, int] | None:
    n = len(mask)
    if n == 0:
        return None

    start = None
    for i in range(0, max(1, n - start_win + 1)):
        if mask[i : i + start_win].sum() >= start_need:
            start = i
            break
    if start is None:
        return None

    end = None
    for j in range(n - 1, end_win - 2, -1):
        if mask[j - end_win + 1 : j + 1].sum() >= end_need:
            end = j
            break
    if end is None or end < start:
        return None

    return start, end


def trim_edges_vad(
    x: np.ndarray,
    sr: int,
    trim_threshold_s: float = 0.75,
    pad_s: float = 0.3,
    aggressiveness: int = 2,
    frame_ms: int = 30,
) -> tuple[np.ndarray, int, int, dict]:
    """
    Returns (trimmed_audio, start_sample, end_sample, info)
    where start/end are in ORIGINAL sample indices (end exclusive).
    """
    x = to_mono_float32(x)

    mask = vad_speech_mask(x, sr, aggressiveness=aggressiveness, frame_ms=frame_ms)
    span = find_speech_span_debounced(mask)

    frame_len = int(sr * frame_ms / 1000)

    if span is None:
        return x, 0, len(x), {"kept_reason": "no_speech_detected", "trimmed": False}

    first_f, last_f = span
    speech_start = first_f * frame_len
    speech_end = (last_f + 1) * frame_len  # end exclusive

    # cap edge gaps to <= pad_s
    max_gap = int(pad_s * sr)
    start = max(0, speech_start - max_gap)
    end = min(len(x), speech_end + max_gap)

    lead_ns = speech_start / sr
    trail_ns = (len(x) - speech_end) / sr

    info = {
        "lead_non_speech_s": float(lead_ns),
        "trail_non_speech_s": float(trail_ns),
        "speech_start_s": float(speech_start / sr),
        "speech_end_s": float(speech_end / sr),
        "max_edge_gap_s": float(pad_s),
        "trimmed": (start != 0) or (end != len(x)),
    }
    
    # --- DEBUG: edge trimming diagnostics ---
    out_head_gap_s  = (speech_start - start) / sr
    out_tail_gap_s  = (end - speech_end) / sr

    print(
        f"[TRIM DEBUG] "
        f"speech_start={speech_start/sr:.3f}s, "
        f"speech_end={speech_end/sr:.3f}s | "
        f"start={start/sr:.3f}s, "
        f"end={end/sr:.3f}s | "
        f"out_head_gap={out_head_gap_s:.3f}s, "
        f"out_tail_gap={out_tail_gap_s:.3f}s"
    )
    # --------------------------------------
    return x[start:end], start, end, info


def peak_normalise_dbfs(x: np.ndarray, target_dbfs: float = -1.0) -> tuple[np.ndarray, dict]:
    """
    Peak normalise (not loudness normalise). dBFS is relative to full-scale 1.0.
    """
    x = np.asarray(x, dtype=np.float32)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= 0.0:
        return x, {"peak_before": peak, "gain": 1.0, "peak_after": peak}

    target_lin = 10 ** (target_dbfs / 20.0)  # e.g. -1 dBFS -> 0.89125
    gain = target_lin / peak
    y = x * gain
    peak_after = float(np.max(np.abs(y)))

    # Safety clip if any numerical overshoot
    y = np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)
    return y, {"peak_before": peak, "gain": gain, "peak_after": peak_after}


def resample_to(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)

    if resample_poly is None:
        raise RuntimeError(
            "scipy not available for resampling. Install scipy or switch to librosa."
        )

    # polyphase rational approximation
    g = math.gcd(sr_in, sr_out)
    up = sr_out // g
    down = sr_in // g
    y = resample_poly(x.astype(np.float32, copy=False), up=up, down=down)
    return y.astype(np.float32, copy=False)


def process_tree(
    in_dir: Path,
    out_root: Path,
    *,
    audio_dirname: str = "Audio",
    audio16_dirname: str = "Audio16k",
    suffix: str = "",
    trim_threshold_s: float = 0.75,
    pad_s: float = 0.06,
    aggressiveness: int = 2,
    frame_ms: int = 30,
    target_dbfs: float = -1.0,
    wav_subtype: str = "PCM_16",
    overwrite: bool = False,

    # NEW:
    chain: tuple[str, ...] = ("trim", "norm"),      # processing steps before output
    do_hpf150: bool = False,
    do_dfn: bool = False,
    deepfilter_bin: str = "deepFilter",
    deepfilter_args: tuple[str, ...] = (),
    final_norm: bool = True,                        # keep output at -1 dBFS after everything
) -> None:
    in_dir = Path(in_dir)
    out_root = Path(out_root)

    wavs = sorted(in_dir.rglob("*.wav"))
    if not wavs:
        print(f"No wav files found in {in_dir}")
        return

    trimmed_n = 0
    for wav_path in wavs:
        rel = wav_path.relative_to(in_dir)

        # Expect: in_dir/SPKID/<anything>/<file>.wav
        # Output: out_root/SPKID/Audio/<file>.wav and out_root/SPKID/Audio16k/<file>.wav
        if len(rel.parts) < 2:
            # wav directly under in_dir with no speaker folder; skip or handle separately
            print(f"SKIP (no speaker subdir): {rel}")
            continue

        spk_root = out_root / rel.parts[0]
        out_native = spk_root / audio_dirname / f"{rel.stem}{suffix}.wav"
        out_16k    = spk_root / audio16_dirname / f"{rel.stem}{suffix}.wav"

        if not overwrite and out_native.exists() and out_16k.exists():
            continue

        x, sr = sf.read(wav_path, always_2d=False)
        x = to_mono_float32(x)

        # Track these for logging
        info = {"trimmed": False}
        norm_info = {"peak_before": float(np.max(np.abs(x))) if x.size else 0.0, "gain": 1.0}

        y = x

        for step in chain:
            step = step.lower()

            if step == "hpf150":
                if do_hpf150:
                    y = highpass_150hz(y, sr, cutoff_hz=150.0, order=4)

            elif step == "norm":
                y, norm_info = peak_normalise_dbfs(y, target_dbfs=target_dbfs)

            elif step == "clearvoice":
                y = apply_clearvoice_file(
                    y, sr,
                    task="speech_enhancement",
                    model_names=["MossFormer2_SE_48K"],
                )

            elif step == "dfn":
                if do_dfn:
                    y = apply_deepfilternet_cli(
                        y, sr,
                        deepfilter_bin=deepfilter_bin,
                        extra_args=deepfilter_args,
                    )

            elif step == "trim":
                y, start, end, info = trim_edges_vad(
                    y,
                    sr,
                    trim_threshold_s=trim_threshold_s,
                    pad_s=pad_s,
                    aggressiveness=aggressiveness,
                    frame_ms=frame_ms,
                )

            else:
                raise ValueError(f"Unknown chain step: {step}")

        # Optional: enforce final peak after DF/trim
        if final_norm:
            y, norm_info = peak_normalise_dbfs(y, target_dbfs=target_dbfs)

        out_native.parent.mkdir(parents=True, exist_ok=True)
        out_16k.parent.mkdir(parents=True, exist_ok=True)

        sf.write(out_native, y, sr, subtype=wav_subtype)

        y16 = resample_to(y, sr_in=sr, sr_out=16000)
        sf.write(out_16k, y16, 16000, subtype=wav_subtype)

        print(
            f"{'TRIM' if info.get('trimmed') else 'KEEP'}  {rel}  "
            f"sr={sr}  peak_before={norm_info.get('peak_before', 0.0):.4f}  "
            f"gain={norm_info.get('gain', 1.0):.3f}"
        )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir", type=Path)
    ap.add_argument("out_root", type=Path)
    ap.add_argument("out_dir_native", type=Path)
    ap.add_argument("out_dir_16k", type=Path)

    ap.add_argument("--threshold_ms", type=int, default=750)
    ap.add_argument("--pad_ms", type=int, default=60)
    ap.add_argument("--vad_mode", type=int, default=2, choices=[0, 1, 2, 3])
    ap.add_argument("--frame_ms", type=int, default=30, choices=[10, 20, 30])

    ap.add_argument("--target_dbfs", type=float, default=-1.0)
    ap.add_argument("--suffix", type=str, default="")
    ap.add_argument("--subtype", type=str, default="PCM_16")
    ap.add_argument("--overwrite", action="store_true")

    args = ap.parse_args()

    process_tree(
        args.in_dir,
        args.out_root,
        audio_dirname=args.audio_dirname,
        audio16_dirname=args.audio16_dirname,
        suffix=args.suffix,
        trim_threshold_s=args.threshold_ms / 1000.0,
        pad_s=args.pad_ms / 1000.0,
        aggressiveness=args.vad_mode,
        frame_ms=args.frame_ms,
        target_dbfs=args.target_dbfs,
        wav_subtype=args.subtype,
        overwrite=args.overwrite,
    )