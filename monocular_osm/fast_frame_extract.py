"""Fast grab-skipping video frame extractor preserving ``frame_extraction`` semantics.

Kept separate from :mod:`monocular_osm.frame_extraction` so historical hash-pinned
audit replays referencing ``SAMPLER_SHA`` remain byte-identical while live runs skip
YUV->BGR color conversion and numpy buffer allocation on dropped frames via
``cv2.VideoCapture.grab()``.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .frame_extraction import (
    _MAX_MISSING_FRACTION,
    _MIN_MISSING_S,
    ExtractedFrames,
    FrameExtractionError,
    FrameSequence,
    TruncatedVideoError,
)


def extract_frames_fast(
    video_path: Path,
    *,
    stride: int = 6,
    max_frames: int | None = 400,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    memory_mb: float = 512.0,
    max_width: int | None = None,
    sample_count: int | None = None,
) -> ExtractedFrames:
    """Bit-identical equivalent of :func:`monocular_osm.frame_extraction.extract_frames`
    that uses ``cap.grab()`` to skip non-retained frames (~5x faster on 1080p/4K MP4)."""
    video_path = Path(video_path)
    if stride <= 0 or (max_frames is not None and max_frames <= 0):
        raise ValueError("stride and max_frames must be positive")
    if max_width is not None and max_width <= 0:
        raise ValueError("max_width must be positive")
    if sample_count is not None and sample_count <= 0:
        raise ValueError("sample_count must be positive")
    frames = FrameSequence(memory_mb)
    if not video_path.exists():
        raise FrameExtractionError(f"video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FrameExtractionError(f"cv2 failed to open: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    start_frame = int(start_sec * fps)
    if end_sec is not None:
        end_frame: int | None = int(end_sec * fps)
    elif total > 0:
        end_frame = total
    else:
        end_frame = None

    planned_dense_count = None
    keep_indices = None
    if sample_count is not None and end_frame is not None:
        horizon = min(end_frame, total) if total > 0 else end_frame
        planned_dense_count = max(0, (horizon - start_frame + stride - 1) // stride)
        if max_frames is not None:
            planned_dense_count = min(planned_dense_count, max_frames)
        keep_indices = np.linspace(
            0, max(planned_dense_count - 1, 0),
            min(sample_count, planned_dense_count),
        ).astype(int).tolist()
    keep_set = set(keep_indices) if keep_indices is not None else None

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    timestamps: list[float] = []
    idx = start_frame
    decode_failed = False
    dense_count = 0
    decoded_until = None
    can_grab = callable(getattr(cap, "grab", None)) and callable(getattr(cap, "retrieve", None))
    try:
        while (end_frame is None or idx < end_frame) and (
                keep_set is not None or max_frames is None or dense_count < max_frames):
            is_stride_hit = ((idx - start_frame) % stride == 0
                             and (max_frames is None or dense_count < max_frames))
            want_frame = is_stride_hit and (keep_set is None or dense_count in keep_set)
            if want_frame or not can_grab:
                ok, frame = cap.read()
                if not ok:
                    decode_failed = True
                    break
                pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                decoded_until = pos_ms / 1000.0 if pos_ms is not None and pos_ms > 0 else idx / fps
                if want_frame:
                    if max_width is not None and frame.shape[1] > max_width:
                        height = max(1, round(frame.shape[0] * max_width / frame.shape[1]))
                        frame = cv2.resize(frame, (max_width, height), interpolation=cv2.INTER_AREA)
                    frames.append(frame)
                    timestamps.append(decoded_until)
            else:
                if not cap.grab():
                    decode_failed = True
                    break
                decoded_until = idx / fps
            if is_stride_hit:
                dense_count += 1
            idx += 1
    except BaseException:
        frames.close()
        raise
    finally:
        cap.release()

    if not frames:
        frames.close()
        raise FrameExtractionError(
            f"no frames extracted (start={start_sec}s end={end_sec} stride={stride})"
        )

    horizon = [h for h in (end_sec, total / fps if total > 0 else None) if h is not None]
    expected_end = min(horizon) if horizon else None
    if decode_failed and expected_end is not None:
        wanted = expected_end - start_sec
        missing = expected_end - decoded_until
        if (wanted > 0 and missing > _MIN_MISSING_S
                and missing > _MAX_MISSING_FRACTION * wanted):
            frames.close()
            raise TruncatedVideoError(
                f"{video_path.name} stops decoding at {decoded_until:.0f} s but the "
                f"analysed window runs to {expected_end:.0f} s (container declares "
                f"{total / fps:.0f} s): the file is truncated or corrupt. Delete it "
                f"and re-download; analysing {decoded_until - start_sec:.0f} s of a "
                f"{wanted:.0f} s window would silently give a wrong answer.")

    if keep_set is not None and dense_count != planned_dense_count:
        frames.close()
        dense = extract_frames_fast(video_path, stride=stride, max_frames=max_frames,
                                    start_sec=start_sec, end_sec=end_sec,
                                    memory_mb=memory_mb, max_width=max_width)
        selected = FrameSequence(memory_mb)
        try:
            indices = np.linspace(0, len(dense.frames) - 1,
                                  min(sample_count, len(dense.frames))).astype(int).tolist()
            selected_times = []
            for index in indices:
                selected.append(dense.frames[index])
                selected_times.append(dense.timestamps[index])
            return ExtractedFrames(
                selected, selected_times, dense.fps, dense.total_frames,
                dense.decoded_until_s, dense.expected_until_s,
                sampling={"mode": "linspace", "dense_count": len(dense.frames),
                          "dense_indices": indices, "requested_sample_count": sample_count,
                          "sample_count": len(indices), "metadata_shortfall_recovered": True})
        except BaseException:
            selected.close()
            raise
        finally:
            dense.close()

    return ExtractedFrames(frames=frames, timestamps=timestamps, fps=fps,
                           total_frames=total, decoded_until_s=decoded_until,
                           expected_until_s=expected_end,
                           sampling={"mode": "linspace" if keep_set is not None else "dense",
                                     "dense_count": dense_count, "dense_indices": keep_indices,
                                     "requested_sample_count": sample_count,
                                     "sample_count": len(frames)})
