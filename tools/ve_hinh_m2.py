"""ve_hinh_m2.py - Vẽ 4 hình của Mô-đun 2 trong báo cáo từ kết quả bước 03 và 04.

Hình tạo ra (trong thư mục --out):
    canchinh_tho_tinh.png          Hình 2.7: hệ COLMAP -> sau căn thô -> sau ICP   (dữ liệu thật)
    icp_nguyen_ly.png              Hình 2.8: nguyên lý ICP                         (minh hoạ, dữ liệu giả lập)
    can_chinh_m2.png               Hình TN2: mặt bằng + nhìn ngang sau căn chỉnh   (dữ liệu thật)
    phan_bo_khoang_cach_bim.png    Hình 5.4.3: phân bố khoảng cách điểm - BIM      (dữ liệu thật)

Toạ độ được dời về gốc cục bộ (góc dưới-trái của BIM, làm tròn xuống mét) để không lộ toạ độ thật.
Script chỉ đọc file, không sửa file kết quả nào.

Ví dụ (chạy trong thư mục dự án):
    venv\\Scripts\\python.exe tools\\ve_hinh_m2.py
"""
import argparse
import json
import os

import numpy as np
import open3d as o3d
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CB, CP = "#1f3b73", "#e8862a"   # xanh = BIM, cam = đám mây điểm


def umeyama(src, dst):
    """Phép đồng dạng giống hệt bước căn thô của 04_registration.py."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum()
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = mu_d - s * R @ mu_s
    return T


def apply(T, P):
    return (np.c_[P, np.ones(len(P))] @ T.T)[:, :3]


def plan(ax, P, B, title, z0, z1):
    sb = (B[:, 2] > z0) & (B[:, 2] < z1)
    sp = (P[:, 2] > z0) & (P[:, 2] < z1)
    ax.scatter(P[sp, 0], P[sp, 1], s=0.5, c=CP, alpha=0.35, lw=0, rasterized=True)
    ax.scatter(B[sb, 0], B[sb, 1], s=0.5, c=CB, lw=0, rasterized=True)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("x cục bộ (m)")
    ax.set_ylabel("y cục bộ (m)")
    ax.grid(alpha=0.3)


def hinh_tn2(P, B, out):
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1, 1.25]})
    plan(ax[0], P, B, "Mặt bằng: lát cắt cao 0,5–2,0 m trên sàn", *ZSLICE)
    ax[1].scatter(B[:, 0], B[:, 2], s=0.4, c=CB, alpha=0.12, lw=0, rasterized=True)
    ax[1].scatter(P[:, 0], P[:, 2], s=0.4, c=CP, alpha=0.3, lw=0, rasterized=True)
    ax[1].set_aspect("equal")
    ax[1].set_title("Nhìn ngang theo phương y")
    ax[1].set_xlabel("x cục bộ (m)")
    ax[1].set_ylabel("cao độ z (m)")
    ax[1].grid(alpha=0.3)
    h = [Line2D([], [], marker="o", ls="", color=CB, label="BIM tầng khảo sát"),
         Line2D([], [], marker="o", ls="", color=CP, label="Đám mây điểm đã căn chỉnh")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False)
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    plt.savefig(os.path.join(out, "can_chinh_m2.png"), dpi=150)
    plt.close(fig)


def hinh_tho_tinh(P, B, o, picks, T, out, fit_before, fit_after):
    Ps = np.asarray(picks["source_points"], float)
    Qt = np.asarray(picks["target_points"], float)
    T0 = umeyama(Ps, Qt)                       # căn thô: tính lại từ 5 cặp điểm
    Praw = apply(np.linalg.inv(T), P + o)      # đưa ngược về hệ COLMAP
    Pc = apply(T0, Praw) - o                   # trạng thái sau căn thô
    Qp = Qt - o
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.8))
    ax[0].scatter(Praw[:, 0], Praw[:, 2], s=0.4, c=CP, alpha=0.25, lw=0, rasterized=True)
    ax[0].scatter(Ps[:, 0], Ps[:, 2], s=60, marker="x", c="crimson", zorder=3)
    for k in range(len(Ps)):
        ax[0].annotate(str(k + 1), (Ps[k, 0], Ps[k, 2]), xytext=(4, 4), textcoords="offset points",
                       color="crimson", fontsize=11, weight="bold")
    ax[0].set_aspect("equal")
    ax[0].set_title("(a) Đám mây điểm trong hệ COLMAP\n(không có đơn vị, hướng tuỳ ý)")
    ax[0].set_xlabel("trục X (đơn vị COLMAP)")
    ax[0].set_ylabel("trục Z (đơn vị COLMAP)")
    ax[0].grid(alpha=0.3)
    plan(ax[1], Pc, B, f"(b) Sau căn chỉnh thô từ {len(Ps)} cặp điểm\n(fitness {fit_before:.2f})".replace(".", ","), *ZSLICE)
    ax[1].scatter(Qp[:, 0], Qp[:, 1], s=60, marker="x", c="crimson", zorder=3)
    for k in range(len(Qp)):
        ax[1].annotate(str(k + 1), (Qp[k, 0], Qp[k, 1]), xytext=(4, 4), textcoords="offset points",
                       color="crimson", fontsize=11, weight="bold")
    plan(ax[2], P, B, f"(c) Sau ICP ba mức\n(fitness {fit_after:.2f})".replace(".", ","), *ZSLICE)
    lo, hi = B[:, :2].min(0) - 1.5, B[:, :2].max(0) + 1.5
    for a in ax[1:]:
        a.set_xlim(lo[0], hi[0])
        a.set_ylim(lo[1], hi[1])
    h = [Line2D([], [], marker="o", ls="", color=CB, label="BIM tầng khảo sát"),
         Line2D([], [], marker="o", ls="", color=CP, label="Đám mây điểm"),
         Line2D([], [], marker="x", ls="", color="crimson", label="Điểm chọn")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.savefig(os.path.join(out, "canchinh_tho_tinh.png"), dpi=150)
    plt.close(fig)


def hinh_phan_bo(d, out):
    n = d[d < 0.5]
    print(f"[KC] {len(d):,} điểm; trong 0,125 m: {(d <= 0.125).mean():.1%}; trong 0,5 m: {len(n) / len(d):.1%}")
    for q in (50, 75, 80, 85, 90):
        print(f"[KC] phân vị {q}% của điểm trong 0,5 m: {np.percentile(n, q):.3f} m")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.hist(n * 100, bins=50, range=(0, 50), color=CP, alpha=0.85, edgecolor="white", lw=0.4)
    top = ax.get_ylim()[1]
    for q, c in ((50, CB), (85, "#b2182b")):
        v = np.percentile(n, q) * 100
        ax.axvline(v, color=c, lw=1.8, ls="--")
        lab = "trung vị" if q == 50 else f"phân vị {q}%"
        ax.text(v + 0.6, top * 0.82, f"{lab}\n{v:.1f} cm".replace(".", ","), color=c, fontsize=10)
    ax.set_xlabel("Khoảng cách từ điểm tới bề mặt BIM gần nhất (cm)")
    ax.set_ylabel("Số điểm")
    ax.set_title(f"Phân bố khoảng cách của các điểm nằm trong 0,5 m quanh BIM ({len(n) / len(d):.0%} số điểm)")
    ax.grid(alpha=0.3, axis="y")
    ax.set_xlim(0, 50)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "phan_bo_khoang_cach_bim.png"), dpi=150)
    plt.close(fig)


def hinh_icp(out):
    """Hình minh hoạ: dữ liệu GIẢ LẬP, không phải dữ liệu công trình."""
    rng = np.random.default_rng(3)
    a = np.c_[np.linspace(0, 6, 25), np.zeros(25)]
    b = np.c_[np.zeros(17), np.linspace(0, 4, 17)]
    S = np.r_[a, b] + rng.normal(0, 0.03, (42, 2))
    S = np.r_[S, [[3.2, 1.9], [4.4, 2.6], [1.8, 3.0]]]          # 3 điểm "đồ đạc"
    th = np.radians(7)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    S0 = S @ R.T + np.array([0.35, 0.25])

    def closest(p):
        c1, c2 = np.array([np.clip(p[0], 0, 6), 0.0]), np.array([0.0, np.clip(p[1], 0, 4)])
        d1, d2 = np.linalg.norm(p - c1), np.linalg.norm(p - c2)
        return (c1, d1) if d1 < d2 else (c2, d2)

    dmax = 1.2
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.6))
    for x in ax:
        x.plot([0, 6], [0, 0], c=CB, lw=3)
        x.plot([0, 0], [0, 4], c=CB, lw=3)
        x.set_aspect("equal")
        x.set_xlim(-0.8, 7)
        x.set_ylim(-0.9, 4.6)
        x.grid(alpha=0.25)
    for p in S0:
        c, d = closest(p)
        if d > dmax:
            ax[0].scatter(*p, marker="x", c="0.5", s=45, zorder=3)
            continue
        ax[0].scatter(*p, c=CP, s=22, zorder=3)
        ax[0].annotate("", xy=c, xytext=p, arrowprops=dict(arrowstyle="->", color="0.45", lw=0.8))
    ax[0].annotate("", xy=(-0.55, 2.0), xytext=(0, 2.0), arrowprops=dict(arrowstyle="->", color=CB, lw=1.8))
    ax[0].annotate("", xy=(3.0, -0.55), xytext=(3.0, 0), arrowprops=dict(arrowstyle="->", color=CB, lw=1.8))
    ax[0].text(3.1, -0.6, r"pháp tuyến $\mathbf{n}$ của bề mặt", color=CB, fontsize=10)
    p = S0[-2]
    ax[0].add_patch(plt.Circle(tuple(p), dmax, fill=False, ls="--", ec="0.5"))
    ax[0].text(p[0] + 0.75, p[1] + 0.95, r"$d_{\max}$", color="0.35", fontsize=11)
    ax[0].set_title("(a) Một vòng lặp: ghép mỗi điểm với bề mặt gần nhất,\n"
                    "bỏ điểm xa hơn $d_{\\max}$, giải $\\mathbf{R},\\mathbf{t}$ theo sai lệch dọc pháp tuyến")
    for p in S:
        c, d = closest(p)
        kw = dict(marker="x", c="0.5", s=45) if d > dmax else dict(c=CP, s=22)
        ax[1].scatter(*p, zorder=3, **kw)
    ax[1].set_title("(b) Sau khi hội tụ: điểm nằm sát tường và sàn;\n"
                    "điểm của vật không có trong BIM vẫn không có cặp")
    h = [Line2D([], [], c=CB, lw=3, label="Bề mặt BIM (tường, sàn)"),
         Line2D([], [], marker="o", ls="", c=CP, label="Điểm của đám mây điểm"),
         Line2D([], [], marker="x", ls="", c="0.5", label="Điểm bị bỏ (xa hơn $d_{\\max}$, vd. đồ đạc)"),
         Line2D([], [], c="0.45", lw=0.8, label="Ghép với bề mặt gần nhất")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False)
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    plt.savefig(os.path.join(out, "icp_nguyen_ly.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Vẽ 4 hình Mô-đun 2 cho báo cáo")
    ap.add_argument("--run", default=r"data\reg\run_room_v4", help="thư mục kết quả bước 04")
    ap.add_argument("--picks", default=r"data\reg\picks_room_v4.json")
    ap.add_argument("--bim", default=r"data\bim_official\tang2\bim_merged.ply")
    ap.add_argument("--out", default=r"hinh_bao_cao")
    ap.add_argument("--floor", type=float, default=4.5, help="cao độ sàn tầng khảo sát (m)")
    ap.add_argument("--n-plot", type=int, default=250000, help="số điểm vẽ (lấy ngẫu nhiên)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    global ZSLICE
    ZSLICE = (a.floor + 0.5, a.floor + 2.0)

    mesh = o3d.io.read_triangle_mesh(a.bim)
    V = np.asarray(mesh.vertices)
    o = np.array([np.floor(V[:, 0].min()), np.floor(V[:, 1].min()), 0.0])   # gốc cục bộ
    mesh.translate(-o)
    B = np.asarray(mesh.sample_points_uniformly(500000).points)

    pc = o3d.io.read_point_cloud(os.path.join(a.run, "registered_pc.ply"))
    Pall = np.asarray(pc.points) - o
    print(f"[LOAD] {len(Pall):,} điểm đã căn chỉnh; gốc cục bộ đã dời (không in toạ độ thật)")

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    d = scene.compute_distance(o3d.core.Tensor(Pall.astype(np.float32))).numpy()

    rng = np.random.default_rng(0)
    P = Pall[rng.choice(len(Pall), min(a.n_plot, len(Pall)), replace=False)]
    T = np.loadtxt(os.path.join(a.run, "transformation.txt"))
    with open(os.path.join(a.run, "metrics.json")) as f:
        m = json.load(f)
    with open(a.picks) as f:
        picks = json.load(f)

    hinh_tho_tinh(P, B, o, picks, T, a.out, m["before_icp"]["fitness"], m["after_icp"]["fitness"])
    hinh_icp(a.out)
    hinh_tn2(P, B, a.out)
    hinh_phan_bo(d, a.out)
    print(f"[DONE] Đã lưu 4 hình vào {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
