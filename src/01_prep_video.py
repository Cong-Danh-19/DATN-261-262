"""
01_prep_video.py — Trích xuất frame chất lượng cao từ video cho COLMAP SfM.

Cải tiến:
- Hỗ trợ tham số dòng lệnh (argparse) để dễ chạy trên server từ xa.
- Tối ưu RAM: không lưu toàn bộ thumbnail video vào bộ nhớ.
- An toàn khi import: chỉ dọn dẹp thư mục khi thực thi hàm main().
- Hỗ trợ chuẩn hóa kích thước ảnh (--max-dim) và xuất file log CSV.
"""

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np


def compute_sharpness(gray: np.ndarray) -> float:
    """Đo độ sắc nét bằng phương sai Laplacian (càng cao càng nét)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_motion_diff(prev_thumb: np.ndarray, curr_thumb: np.ndarray) -> float:
    """Đo mức độ khác biệt khung hình (0..255) trên ảnh thu nhỏ 160x90."""
    return float(np.mean(cv2.absdiff(prev_thumb, curr_thumb)))


def extract_frames(
    video_path: Path,
    output_dir: Path,
    target_fps: float = 2.0,
    max_frames: int = 350,
    max_image_dim: int = 1920,
    min_motion_diff: float = 4.0,
    blur_percentile: float = 25.0,
    jpeg_quality: int = 95,
) -> int:
    if not video_path.exists():
        raise FileNotFoundError(f"Không tìm thấy video tại: {video_path}")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở video: {video_path}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / orig_fps if orig_fps > 0 else 0

    print(f"Video: {video_path.name}")
    print(f"  Độ phân giải: {width}x{height} | FPS gốc: {orig_fps:.2f} | Thời lượng: {duration:.1f}s ({total_frames} frames)")

    step = max(1, int(round(orig_fps / target_fps)))
    print(f"  Lấy mẫu mỗi {step} frame (~{orig_fps / step:.2f} fps)")

    # --- Lượt 1: Đánh giá độ sắc nét ---
    candidates = []  # list of (frame_idx, sharpness)
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharpness = compute_sharpness(gray)
            candidates.append((idx, sharpness))
        idx += 1

    if not candidates:
        cap.release()
        raise RuntimeError("Không đọc được frame nào từ video.")

    sharp_map = dict(candidates)
    sharp_values = np.array([c[1] for c in candidates])
    blur_thresh = float(np.percentile(sharp_values, blur_percentile))
    print(f"  Ngưỡng độ nét (percentile {blur_percentile:.0f}%): {blur_thresh:.2f} (trung vị: {np.median(sharp_values):.2f})")

    sharp_candidates = [(i, s) for (i, s) in candidates if s >= blur_thresh]
    print(f"  Frame đạt độ nét: {len(sharp_candidates)} / {len(candidates)}")

    if not sharp_candidates:
        cap.release()
        raise RuntimeError("Tất cả các frame đều dưới ngưỡng độ nét. Hãy giảm --blur-percentile.")

    # --- Lượt 2: Lọc trùng góc nhìn trực tiếp ---
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    target_indices = {i for (i, _) in sharp_candidates}

    kept_indices = []
    last_kept_thumb = None
    cur_idx = 0

    max_target_idx = max(target_indices)
    while cur_idx <= max_target_idx:
        ret, frame = cap.read()
        if not ret:
            break
        if cur_idx in target_indices:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            thumb = cv2.resize(gray, (160, 90))
            if last_kept_thumb is None or compute_motion_diff(last_kept_thumb, thumb) >= min_motion_diff:
                kept_indices.append(cur_idx)
                last_kept_thumb = thumb
        cur_idx += 1

    if not kept_indices:
        cap.release()
        raise RuntimeError("Không có frame nào vượt qua bộ lọc chuyển động. Hãy giảm --min-motion.")

    if len(kept_indices) > max_frames:
        sel = np.linspace(0, len(kept_indices) - 1, max_frames, dtype=int)
        kept_indices = [kept_indices[k] for k in sel]

    scale = min(1.0, max_image_dim / max(width, height))
    out_w = int(round(width * scale))
    out_h = int(round(height * scale))
    print(f"  Số frame xuất cuối cùng: {len(kept_indices)} | Kích thước xuất: {out_w}x{out_h}")

    # --- Lượt 3: Ghi ảnh ra đĩa & lưu log CSV ---
    saved = 0
    log_path = output_dir / "frames_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "frame_idx", "time_s", "blur_score"])

        for f_idx in kept_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            if not ret:
                continue
            if scale < 1.0:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            name = f"frame_{saved:05d}.jpg"
            out_path = output_dir / name
            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            writer.writerow([name, f_idx, f"{f_idx / orig_fps:.2f}", f"{sharp_map.get(f_idx, 0.0):.1f}"])
            saved += 1

    cap.release()
    print(f"Hoàn tất! Đã lưu {saved} ảnh vào {output_dir}")
    return saved


def main():
    parser = argparse.ArgumentParser(description="Trích xuất frame chất lượng cao cho COLMAP.")
    parser.add_argument("--video", type=Path, default=Path("data/meeting_room.mp4"), help="Đường dẫn video đầu vào")
    parser.add_argument("--out", type=Path, default=Path("data/frames"), help="Thư mục lưu ảnh đầu ra")
    parser.add_argument("--fps", type=float, default=2.0, help="Số frame/giây mục tiêu")
    parser.add_argument("--max-frames", type=int, default=350, help="Giới hạn số lượng ảnh tối đa")
    parser.add_argument("--max-dim", type=int, default=1920, help="Giới hạn cạnh dài tối đa của ảnh xuất")
    parser.add_argument("--min-motion", type=float, default=4.0, help="Ngưỡng khác biệt tối thiểu giữa 2 frame liên tiếp")
    parser.add_argument("--blur-percentile", type=float, default=25.0, help="Loại bỏ X%% frame mờ nhất")
    args = parser.parse_args()

    extract_frames(
        video_path=args.video,
        output_dir=args.out,
        target_fps=args.fps,
        max_frames=args.max_frames,
        max_image_dim=args.max_dim,
        min_motion_diff=args.min_motion,
        blur_percentile=args.blur_percentile,
    )


if __name__ == "__main__":
    main()