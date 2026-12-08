"""
prep_images.py - Chuẩn bị ảnh từ một THƯ MỤC ẢNH (thay cho bước 01 khi không có video)

Dùng cho bộ dữ liệu ConSLAM (ảnh PNG chụp liên tục ~10 ảnh/giây) hoặc bất kỳ
thư mục ảnh nào. Script:
  1. Đọc ảnh theo thứ tự tên file (tên ConSLAM là timestamp nên đúng thứ tự thời gian)
  2. Chia thành các "cửa sổ" liên tiếp, mỗi cửa sổ giữ ảnh NÉT NHẤT
  3. Bỏ ảnh gần như trùng ảnh trước (camera đứng yên)
  4. Thu nhỏ cạnh dài về --max-dim, lưu JPG vào data/frames/ + frames_log.csv
     (đúng định dạng mà src/02_run_colmap.py cần)

Ví dụ:
  venv\\Scripts\\python.exe tools\\prep_images.py --src "E:\\ĐATN 261-262\\rgb_2058x1533" --n 400
"""
import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_image(path: Path):
    # cv2.imread không đọc được đường dẫn có dấu tiếng Việt trên Windows -> dùng imdecode
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_jpg(path: Path, img, quality: int):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError(f"Không ghi được {path}")
    buf.tofile(str(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="thư mục chứa ảnh gốc")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "frames"), help="thư mục xuất (mặc định data/frames)")
    ap.add_argument("--n", type=int, default=400, help="số ảnh muốn giữ (300-450 là hợp lý cho COLMAP)")
    ap.add_argument("--max-dim", type=int, default=1600, help="cạnh dài tối đa của ảnh xuất (px)")
    ap.add_argument("--min-diff", type=float, default=3.0, help="sai khác pixel tối thiểu so với ảnh giữ trước đó")
    ap.add_argument("--start", type=int, default=0, help="bỏ qua N ảnh đầu (ví dụ đoạn đứng yên lúc bắt đầu)")
    ap.add_argument("--end", type=int, default=0, help="chỉ dùng tới ảnh thứ N (0 = tới hết)")
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    src = Path(args.src)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    if args.end > 0:
        files = files[:args.end]
    files = files[args.start:]
    if not files:
        raise SystemExit(f"[LỖI] Không có ảnh trong {src}")
    print(f"[INFO] {len(files)} ảnh gốc trong {src}")

    # --- Lượt 1: điểm nét (Laplacian) + ảnh thu nhỏ để so trùng ---
    scores, thumbs = [], []
    for i, p in enumerate(files):
        img = read_image(p)
        if img is None:
            scores.append(-1.0)
            thumbs.append(None)
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, (320, int(320 * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA)
        scores.append(float(cv2.Laplacian(small, cv2.CV_64F).var()))
        thumbs.append(small)
        if (i + 1) % 200 == 0:
            print(f"  đã chấm điểm {i + 1}/{len(files)} ảnh...")
    scores = np.array(scores)

    # --- Chọn ảnh nét nhất mỗi cửa sổ ---
    window = max(1, len(files) // args.n)
    chosen = [s + int(np.argmax(scores[s:s + window])) for s in range(0, len(files), window)]
    chosen = [i for i in chosen if scores[i] > 0]

    # --- Bỏ ảnh gần trùng (đứng yên) ---
    keep, last = [], None
    for i in chosen:
        if last is None or float(np.mean(cv2.absdiff(thumbs[i], last))) >= args.min_diff:
            keep.append(i)
            last = thumbs[i]
    print(f"[INFO] cửa sổ = {window} ảnh -> chọn {len(chosen)}, sau khi bỏ ảnh trùng còn {len(keep)}")

    # --- Xuất JPG ---
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    with open(out / "frames_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "frame_idx", "source", "blur_score"])
        for k, i in enumerate(keep):
            img = read_image(files[i])
            h, wd = img.shape[:2]
            s = min(1.0, args.max_dim / max(h, wd))
            if s < 1.0:
                img = cv2.resize(img, (round(wd * s), round(h * s)), interpolation=cv2.INTER_AREA)
            name = f"frame_{k:05d}.jpg"
            write_jpg(out / name, img, args.quality)
            w.writerow([name, i + args.start, files[i].name, f"{scores[i]:.1f}"])
    print(f"[DONE] Đã lưu {len(keep)} ảnh JPG vào {out} (cạnh dài <= {args.max_dim}px)")


if __name__ == "__main__":
    main()
