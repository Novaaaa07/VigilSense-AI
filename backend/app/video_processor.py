from pathlib import Path
import cv2


def compute_motion_ratio(prev_gray, curr_gray) -> float:
    """Compare two blurred grayscale frames and return fraction of changed pixels."""
    if prev_gray is None:
        return 1.0
    diff = cv2.absdiff(prev_gray, curr_gray)
    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    changed_pixels = cv2.countNonZero(thresh)
    total_pixels = curr_gray.shape[0] * curr_gray.shape[1]
    return changed_pixels / max(1, total_pixels)


def extract_keyframes(
    video_path: str,
    output_dir: str,
    sample_fps: float = 1.0,
    motion_threshold: float = 0.015,
    max_idle_sec: float = 10.0,
) -> dict:
    """Extract only meaningful keyframes where motion occurs or heartbeat interval passes."""
    src = Path(video_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {src}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = round(total_frames / fps, 2)
        frame_step = max(1, int(round(fps / sample_fps)))

        keyframes = []
        prev_gray = None
        last_saved_sec = -max_idle_sec
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_step == 0:
                timestamp_sec = round(frame_idx / fps, 2)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (21, 21), 0)

                motion_ratio = compute_motion_ratio(prev_gray, gray)
                idle_elapsed = timestamp_sec - last_saved_sec

                if motion_ratio >= motion_threshold or idle_elapsed >= max_idle_sec:
                    img_name = f"frame_{frame_idx:05d}.jpg"
                    img_path = out / img_name
                    cv2.imwrite(str(img_path), frame)

                    keyframes.append({
                        "frame_index": frame_idx,
                        "timestamp_sec": timestamp_sec,
                        "motion_score": round(motion_ratio, 4),
                        "image_path": str(img_path),
                    })
                    last_saved_sec = timestamp_sec

                prev_gray = gray

            frame_idx += 1

        return {
            "video": src.name,
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "duration_sec": duration_sec,
            "keyframes": keyframes,
        }
    finally:
        cap.release()