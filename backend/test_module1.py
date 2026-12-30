from pathlib import Path
import cv2
import numpy as np
from app.video_processor import extract_keyframes


def create_sample_cctv_video(output_path: str) -> None:
    """Generate a 6-second synthetic CCTV clip: empty road -> moving car -> empty road."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fps = 20.0
    width, height = 640, 360
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    try:
        for frame_num in range(120):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:] = (35, 35, 40)
            cv2.line(frame, (0, 180), (640, 180), (0, 215, 255), 2)

            if 40 <= frame_num < 80:
                car_x = 40 + (frame_num - 40) * 12
                cv2.rectangle(frame, (car_x, 120), (car_x + 90, 165), (255, 255, 255), -1)

            writer.write(frame)
    finally:
        writer.release()


if __name__ == "__main__":
    sample_video = "data/sample_cctv.mp4"
    frames_dir = "data/frames_module1"

    create_sample_cctv_video(sample_video)
    result = extract_keyframes(sample_video, frames_dir)

    print(f"Video: {result['video']} | FPS: {result['fps']} | Duration: {result['duration_sec']}s")
    print(f"Extracted {len(result['keyframes'])} keyframes out of {result['total_frames']} total frames:")
    for kf in result["keyframes"]:
        print(f"  -> {kf['timestamp_sec']}s | Motion: {kf['motion_score']} | File: {kf['image_path']}")