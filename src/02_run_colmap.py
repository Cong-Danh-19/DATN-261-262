"""
02_run_colmap.py — Pipeline tái tạo 3D (SfM + CLAHE + MVS + Lọc Khối Khép Kín OBB & Poisson Mesh).
Hỗ trợ cả COLMAP 3.8 (--SiftExtraction) và COLMAP 3.11+ (--FeatureExtraction).
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def run_cmd(cmd: list[str], step_name: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"[BƯỚC] {step_name}")
    print(f"[LỆNH] {' '.join(cmd)}")
    print(f"{'=' * 70}\n")

    t0 = time.time()
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
    ret = process.wait()
    elapsed = time.time() - t0

    if ret != 0:
        raise RuntimeError(f"Bước '{step_name}' thất bại (exit code {ret}) sau {elapsed:.1f}s.")
    print(f"\n[OK] Hoàn thành '{step_name}' trong {elapsed:.1f}s")


def is_colmap_311_or_newer(colmap_bin: str) -> bool:
    try:
        res = subprocess.run([colmap_bin, "feature_extractor", "--help"], capture_output=True, text=True)
        return "--FeatureExtraction.use_gpu" in (res.stdout + res.stderr)
    except Exception:
        return False


def pick_largest_sparse_model(sparse_dir: Path) -> Path:
    subdirs = [d for d in sparse_dir.iterdir() if d.is_dir()]
    if not subdirs:
        raise RuntimeError(f"Không tìm thấy mô hình sparse nào trong {sparse_dir}")
    best = max(subdirs, key=lambda d: (d / "points3D.bin").stat().st_size if (d / "points3D.bin").exists() else 0)
    print(f"Đã chọn mô hình sparse lớn nhất: {best}")
    return best


def enhance_undistorted_images_clahe(images_dir: Path) -> None:
    """Tăng tương phản cục bộ (CLAHE) cho ảnh undistorted trước MVS để phục hồi sàn trơn & vùng tối."""
    img_paths = sorted(images_dir.glob("*.jpg"))
    if not img_paths:
        return

    print(f"\n[TIỀN XỬ LÝ MVS] Tăng tương phản cục bộ (CLAHE) cho {len(img_paths)} ảnh undistorted...")
    try:
        import cv2
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        for p in img_paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
            enhanced = cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)
            cv2.imwrite(str(p), enhanced, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print("[OK] Đã tăng tương phản CLAHE (OpenCV).")
    except ImportError:
        from PIL import Image, ImageOps
        for p in img_paths:
            ImageOps.autocontrast(Image.open(p), cutoff=1).save(p, quality=95)
        print("[OK] Đã tăng tương phản AutoContrast (PIL).")


def clean_and_filter_pointcloud(
    input_ply: Path,
    clean_ply: Path,
    mesh_ply: Path,
    voxel_size: float = 0.012,
    max_points_for_mesh: int = 1_500_000,
    poisson_depth: int = 9,
) -> None:
    import open3d as o3d

    print(f"\n{'=' * 70}")
    print("[BƯỚC 7] Lọc khối khép kín OBB (mềm) & Dựng Mesh bằng Open3D")
    print(f"{'=' * 70}\n")

    if not input_ply.exists():
        raise FileNotFoundError(f"Không tìm thấy dense point cloud: {input_ply}")

    pcd = o3d.io.read_point_cloud(str(input_ply))
    n_raw = len(pcd.points)
    print(f"Point cloud gốc: {n_raw:,} điểm")
    if n_raw == 0:
        raise RuntimeError("Point cloud rỗng.")

    # 1. Voxel downsampling
    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    print(f"Sau Voxel Downsample ({voxel_size}m): {len(pcd.points):,} điểm")

    # 2. Xoay theo hệ trục chính (PCA) để xác định lõi rộng (giữ trọn trần thưa & mũi ban công)
    pts = np.asarray(pcd.points)
    center = pts.mean(axis=0)
    centered = pts - center
    _, eigvecs = np.linalg.eigh(np.cov(centered, rowvar=False))
    pts_aligned = centered @ eigvecs

    pcd_temp = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_aligned))
    pcd_core, _ = pcd_temp.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.8)
    pcd_core, _ = pcd_core.remove_radius_outlier(nb_points=5, radius=0.05)
    core_pts = np.asarray(pcd_core.points)

    # Nới biên OBB rộng để ôm trọn trần, sàn (trục 0) và toàn bộ phần vươn của ban công
    z_min, z_max = np.percentile(core_pts[:, 0], [0.05, 99.95])
    z_pad = (z_max - z_min) * 0.15
    x_min, x_max = np.percentile(core_pts[:, 1], [0.1, 99.9])
    y_min, y_max = np.percentile(core_pts[:, 2], [0.1, 99.9])
    xy_pad = 0.55

    mask_box = (
        (pts_aligned[:, 0] >= z_min - z_pad) & (pts_aligned[:, 0] <= z_max + z_pad) &
        (pts_aligned[:, 1] >= x_min - xy_pad) & (pts_aligned[:, 1] <= x_max + xy_pad) &
        (pts_aligned[:, 2] >= y_min - xy_pad) & (pts_aligned[:, 2] <= y_max + xy_pad)
    )
    pcd_cropped = pcd.select_by_index(np.where(mask_box)[0])
    print(f"Sau cắt tia xa theo khung xoay OBB rộng: {len(pcd_cropped.points):,} điểm")

    # 3. Lọc nhiễu rất nhẹ để bảo toàn các mảng trần & sàn mỏng
    pcd_sor, _ = pcd_cropped.remove_statistical_outlier(nb_neighbors=30, std_ratio=2.2)
    pcd_rad, _ = pcd_sor.remove_radius_outlier(nb_points=3, radius=0.05)

    # 4. Giữ lại cụm công trình liên thông chính (DBSCAN)
    labels = np.array(pcd_rad.cluster_dbscan(eps=0.18, min_points=20, print_progress=False))
    if len(labels) > 0 and labels.max() >= 0:
        counts = np.bincount(labels[labels >= 0])
        largest_cluster = int(np.argmax(counts))
        inliers = np.where(labels == largest_cluster)[0]
        pcd_final = pcd_rad.select_by_index(inliers)
        print(f"Sau lọc cụm liên thông chính (cluster #{largest_cluster}): {len(pcd_final.points):,} điểm")
    else:
        pcd_final = pcd_rad

    # 5. Ước lượng vector pháp tuyến chuẩn hóa cho Point Cloud trước khi lưu
    pcd_final.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=30)
    )
    pcd_final.normalize_normals()

    clean_ply.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(clean_ply), pcd_final, write_ascii=False)
    print(f"[OK] Đã lưu point cloud khép kín: {clean_ply}")

    # Giới hạn số điểm trước khi chạy Poisson Mesh
    if len(pcd_final.points) > max_points_for_mesh:
        ratio = max_points_for_mesh / len(pcd_final.points)
        print(f"Giảm mẫu ngẫu nhiên xuống {max_points_for_mesh:,} điểm (tỷ lệ {ratio:.2f}) để tối ưu dựng Mesh...")
        pcd_mesh_in = pcd_final.random_down_sample(ratio)
    else:
        pcd_mesh_in = pcd_final

    print("Đang định hướng pháp tuyến & dựng lưới Poisson...")
    pcd_mesh_in.orient_normals_consistent_tangent_plane(15)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd_mesh_in, depth=poisson_depth, linear_fit=True
    )
    densities = np.asarray(densities)
    vertices_to_remove = densities < np.quantile(densities, 0.05)
    mesh.remove_vertices_by_mask(vertices_to_remove)
    mesh.compute_vertex_normals()

    o3d.io.write_triangle_mesh(str(mesh_ply), mesh)
    print(f"[OK] Đã lưu mesh 3D: {mesh_ply} ({len(mesh.vertices):,} đỉnh, {len(mesh.triangles):,} tam giác)")


def main():
    script_name = Path(__file__).name
    parser = argparse.ArgumentParser(description="Chạy pipeline tái tạo 3D COLMAP + Open3D.")
    parser.add_argument("--frames-dir", type=Path, default=Path("data/frames"), help="Thư mục chứa ảnh đầu vào")
    parser.add_argument("--workspace", type=Path, default=Path("data/colmap_workspace"), help="Thư mục workspace COLMAP")
    parser.add_argument("--out-dir", type=Path, default=Path("data/pointclouds"), help="Thư mục lưu file .ply đầu ra")
    parser.add_argument("--from-step", type=int, default=1, choices=range(1, 8), help="Bắt đầu từ bước (1..7)")
    parser.add_argument("--stop-after-undistort", action="store_true", help="Dừng sau bước 4")
    parser.add_argument("--cpu-sfm", action="store_true", help="Chạy SfM bước 1-2 hoàn toàn trên CPU")
    parser.add_argument("--no-clahe", action="store_true", help="Tắt tăng tương phản CLAHE trước MVS")
    parser.add_argument("--voxel-size", type=float, default=0.012, help="Kích thước voxel lọc nhiễu (mét)")
    parser.add_argument("--poisson-depth", type=int, default=9, help="Độ sâu cây octree cho Poisson Mesh")
    args = parser.parse_args()

    frames_dir: Path = args.frames_dir
    workspace_dir: Path = args.workspace
    db_path = workspace_dir / "database.db"
    sparse_dir = workspace_dir / "sparse"
    dense_dir = workspace_dir / "dense"
    fused_ply = dense_dir / "fused.ply"

    clean_ply = args.out_dir / "room_clean.ply"
    mesh_ply = args.out_dir / "room_mesh.ply"

    if args.from_step == 7:
        clean_and_filter_pointcloud(
            input_ply=fused_ply,
            clean_ply=clean_ply,
            mesh_ply=mesh_ply,
            voxel_size=args.voxel_size,
            poisson_depth=args.poisson_depth,
        )
        return

    colmap_bin = shutil.which("colmap")
    if colmap_bin is None:
        raise RuntimeError("Không tìm thấy lệnh 'colmap' trong PATH.")

    if not frames_dir.exists() or not any(frames_dir.glob("*.jpg")):
        raise RuntimeError(f"Chưa có ảnh trong {frames_dir}. Hãy chạy script trích xuất frame trước.")

    if args.from_step == 1 and workspace_dir.exists():
        print(f"Xóa workspace cũ: {workspace_dir}")
        shutil.rmtree(workspace_dir)

    workspace_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    dense_dir.mkdir(parents=True, exist_ok=True)

    new_cli = is_colmap_311_or_newer(colmap_bin)
    ext_gpu_flag = "--FeatureExtraction.use_gpu" if new_cli else "--SiftExtraction.use_gpu"
    match_gpu_flag = "--FeatureMatching.use_gpu" if new_cli else "--SiftMatching.use_gpu"
    use_gpu_sfm = "0" if args.cpu_sfm else "1"

    if args.cpu_sfm:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    # Bước 1: Feature Extraction
    if args.from_step <= 1:
        run_cmd(
            [
                colmap_bin, "feature_extractor",
                "--database_path", str(db_path),
                "--image_path", str(frames_dir),
                "--ImageReader.camera_model", "OPENCV",
                "--ImageReader.single_camera", "1",
                ext_gpu_flag, use_gpu_sfm,
                "--SiftExtraction.max_num_features", "8192",
                "--SiftExtraction.peak_threshold", "0.004",
                "--SiftExtraction.edge_threshold", "15",
            ],
            "1/7 Feature Extraction (SIFT)",
        )

    # Bước 2: Exhaustive Matching
    if args.from_step <= 2:
        run_cmd(
            [
                colmap_bin, "exhaustive_matcher",
                "--database_path", str(db_path),
                match_gpu_flag, use_gpu_sfm,
            ],
            "2/7 Exhaustive Feature Matching",
        )

    # Bước 3: Sparse Reconstruction
    if args.from_step <= 3:
        run_cmd(
            [
                colmap_bin, "mapper",
                "--database_path", str(db_path),
                "--image_path", str(frames_dir),
                "--output_path", str(sparse_dir),
                "--Mapper.ba_refine_focal_length", "1",
                "--Mapper.ba_refine_principal_point", "0",
                "--Mapper.ba_refine_extra_params", "1",
                "--Mapper.min_num_matches", "10",
                "--Mapper.abs_pose_min_num_inliers", "15",
                "--Mapper.abs_pose_min_inlier_ratio", "0.15",
            ],
            "3/7 Sparse Reconstruction (Incremental SfM)",
        )

    best_sparse = pick_largest_sparse_model(sparse_dir)

    # Bước 4: Image Undistortion
    if args.from_step <= 4:
        run_cmd(
            [
                colmap_bin, "image_undistorter",
                "--image_path", str(frames_dir),
                "--input_path", str(best_sparse),
                "--output_path", str(dense_dir),
                "--output_type", "COLMAP",
                "--max_image_size", "2000",
            ],
            "4/7 Image Undistortion",
        )

    if args.stop_after_undistort:
        print(f"\n[DỪNG] Đã hoàn thành tới bước 4. Chạy tiếp MVS bằng: python src/{script_name} --from-step 5")
        return

    # Bước 5: CLAHE + PatchMatch Stereo
    if args.from_step <= 5:
        if not args.no_clahe:
            enhance_undistorted_images_clahe(dense_dir / "images")
        run_cmd(
            [
                colmap_bin, "patch_match_stereo",
                "--workspace_path", str(dense_dir),
                "--workspace_format", "COLMAP",
                "--PatchMatchStereo.geom_consistency", "1",
                "--PatchMatchStereo.window_radius", "9",
                "--PatchMatchStereo.filter_min_ncc", "0.01",
                "--PatchMatchStereo.filter_geom_consistency_max_cost", "2.0",
                "--PatchMatchStereo.num_iterations", "5",
            ],
            "5/7 Dense Stereo Matching (PatchMatch - yêu cầu CUDA)",
        )

    # Bước 6: Stereo Fusion
    if args.from_step <= 6:
        run_cmd(
            [
                colmap_bin, "stereo_fusion",
                "--workspace_path", str(dense_dir),
                "--workspace_format", "COLMAP",
                "--input_type", "geometric",
                "--StereoFusion.min_num_pixels", "2",
                "--StereoFusion.max_reproj_error", "4.5",
                "--StereoFusion.max_depth_error", "0.03",
                "--output_path", str(fused_ply),
            ],
            "6/7 Stereo Fusion -> fused.ply",
        )

    # Bước 7: Clean & Mesh
    if args.from_step <= 7:
        clean_and_filter_pointcloud(
            input_ply=fused_ply,
            clean_ply=clean_ply,
            mesh_ply=mesh_ply,
            voxel_size=args.voxel_size,
            poisson_depth=args.poisson_depth,
        )

    print(f"\n{'=' * 70}")
    print("HOÀN TẤT TOÀN BỘ PIPELINE!")
    print(f"  - Sparse model    : {best_sparse}")
    print(f"  - Dense raw PLY   : {fused_ply}")
    print(f"  - Point cloud sạch: {clean_ply}")
    print(f"  - Mesh 3D         : {mesh_ply}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[LỖI] {exc}", file=sys.stderr)
        sys.exit(1)
