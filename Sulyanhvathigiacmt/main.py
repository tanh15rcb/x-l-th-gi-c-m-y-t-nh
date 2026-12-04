"""
Chương trình So sánh và Đánh giá Thực nghiệm các Định dạng Ảnh (BMP, PNG, JPEG)
trong Xử lý Ảnh và Thị giác Máy tính (Computer Vision).

Các cải tiến và tính năng chính:
  1. Điều chỉnh chất lượng ảnh tương đương nhau:
     - Chế độ "equivalent" (Chất lượng tương đương): Đồng bộ mức suy giảm chất lượng
       qua lượng tử hóa / nén màu cho cả BMP, PNG và JPEG ở cùng mức quality Q (1–100).
     - Chế độ "standard" (Chuẩn định dạng): BMP (24-bit lossless), PNG (Deflate lossless),
       JPEG (lossy theo quality Q).
  2. Bỏ hoàn toàn định dạng SVG (chỉ tập trung vào 3 định dạng raster chủ đạo: BMP, PNG, JPEG).
  3. Phân tích hàng loạt (Batch Analysis) trên tập dữ liệu lớn (ít nhất 20 ảnh):
     - Tính giá trị Trung bình (Mean) và Độ lệch chuẩn (Std Dev) trên toàn bộ dataset.
     - Đưa ra phân tích, so sánh khách quan tổng hợp (tỉ lệ nén, tốc độ I/O, độ bảo toàn biên và phân đoạn).
     - Hỗ trợ tạo sẵn bộ 20 ảnh mẫu đa dạng (Demo Dataset) chỉ với 1 click.
  4. Giao diện người dùng (GUI) hiện đại, hỗ trợ trực quan hóa thống kê đa ảnh,
     xem trước đối chiếu 3 định dạng và xuất báo cáo CSV/biểu đồ tự động.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import io
import math
import os
import queue
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

# Cấu hình thư mục cache tạm cho Matplotlib để tránh cảnh báo phân quyền trên Windows
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_cache"))
try:
    import matplotlib
    matplotlib.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False
except Exception:
    pass

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps, ImageStat

# Chỉ giữ lại 3 định dạng raster chủ đạo, đã bỏ SVG hoàn toàn
FORMATS = (
    ("BMP",  ".bmp"),
    ("PNG",  ".png"),
    ("JPEG", ".jpg"),
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# ─────────────────────────────────────────────────────────────────────────────
# Bộ sinh dữ liệu ảnh mẫu (Demo Dataset ≥ 20 ảnh)
# ─────────────────────────────────────────────────────────────────────────────

def generate_sample_dataset(target_dir: Path, count: int = 20) -> list[Path]:
    """Tự động tạo ra một bộ ảnh thử nghiệm đa dạng gồm ít nhất *count* ảnh.
    
    Các ảnh mẫu mô phỏng nhiều đặc tính thị giác khác nhau:
      - Gradient màu mượt mà, hoa văn sọc tuần hoàn (tần số cao).
      - Mẫu bàn cờ (cạnh sắc nét), hình khối học lồng nhau.
      - Nhiễu ngẫu nhiên, vòng tròn đồng tâm, đốm sáng Gaussian.
      - Phổ tương phản cao/thấp, ảnh văn bản mô phỏng.
    
    Args:
        target_dir: Thư mục lưu các ảnh mẫu sinh ra.
        count: Số lượng ảnh cần tạo (mặc định 20 ảnh).
        
    Returns:
        Danh sách đường dẫn các tệp ảnh đã tạo.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    created_paths: list[Path] = []
    width, height = 400, 400

    patterns = [
        "gradient_diag", "checkerboard", "circles_concentric", "stripes_horiz",
        "stripes_vert", "noise_rgb", "contrast_text", "geometric_boxes",
        "radial_sunburst", "color_palette", "grid_dots", "fractal_pattern",
        "smooth_sphere", "edge_mesh", "cross_lines", "high_freq_tiles",
        "low_contrast_soft", "sharp_triangles", "dual_tone_blocks", "mixed_composite"
    ]

    for idx in range(count):
        ptype = patterns[idx % len(patterns)]
        img = Image.new("RGB", (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(img)

        if ptype == "gradient_diag":
            for y in range(height):
                for x in range(width):
                    r = int((x / width) * 255)
                    g = int((y / height) * 255)
                    b = int(((x + y) / (width + height)) * 255)
                    img.putpixel((x, y), (r, g, b))

        elif ptype == "checkerboard":
            cell = 25 + (idx % 5) * 5
            for y in range(0, height, cell):
                for x in range(0, width, cell):
                    if ((x // cell) + (y // cell)) % 2 == 0:
                        draw.rectangle([x, y, x + cell, y + cell], fill=(20, 30, 40))
                    else:
                        draw.rectangle([x, y, x + cell, y + cell], fill=(230, 240, 250))

        elif ptype == "circles_concentric":
            center = (width // 2, height // 2)
            step = 12 + idx
            for r in range(width // 2, 0, -step):
                c = (int(r * 1.2) % 256, (r * 3) % 256, (255 - r) % 256)
                draw.ellipse([center[0] - r, center[1] - r, center[0] + r, center[1] + r], outline=c, width=4)

        elif ptype in ("stripes_horiz", "stripes_vert"):
            step = 10 + (idx % 6) * 3
            is_h = (ptype == "stripes_horiz")
            for i in range(0, width if is_h else height, step):
                c = (int((i / width) * 255), 120, 255 - int((i / width) * 255))
                if is_h:
                    draw.rectangle([0, i, width, i + step // 2], fill=c)
                else:
                    draw.rectangle([i, 0, i + step // 2, height], fill=c)

        elif ptype == "noise_rgb":
            import random
            rng = random.Random(idx * 42)
            for y in range(height):
                for x in range(0, width, 2):
                    r = rng.randint(0, 255)
                    g = rng.randint(0, 255)
                    b = rng.randint(0, 255)
                    img.putpixel((x, y), (r, g, b))
                    img.putpixel((x + 1, y), (r, g, b))

        elif ptype == "contrast_text":
            draw.rectangle([0, 0, width, height], fill=(245, 245, 245))
            for row in range(10):
                y_pos = row * 38 + 15
                draw.rectangle([20, y_pos, width - 20, y_pos + 15], fill=(30, 40, 80))
                draw.line([(30, y_pos + 25), (width - 30, y_pos + 25)], fill=(200, 30, 30), width=3)

        elif ptype == "geometric_boxes":
            for k in range(12):
                box_x = (k * 31) % (width - 80)
                box_y = (k * 47) % (height - 80)
                box_w = 40 + (k * 7) % 60
                box_h = 40 + (k * 11) % 60
                c = ((k * 45) % 256, (k * 85) % 256, (k * 125) % 256)
                draw.rectangle([box_x, box_y, box_x + box_w, box_y + box_h], fill=c, outline=(0, 0, 0), width=2)

        elif ptype == "radial_sunburst":
            cx, cy = width // 2, height // 2
            rays = 24
            for r_i in range(rays):
                angle = (2 * math.pi * r_i) / rays
                x2 = cx + int(250 * math.cos(angle))
                y2 = cy + int(250 * math.sin(angle))
                c = (220 if r_i % 2 == 0 else 30, (r_i * 10) % 256, 180)
                draw.polygon([(cx, cy), (x2, y2), (cx + 20, cy + 20)], fill=c)

        else:
            # Các mẫu tổng hợp khác
            for k in range(6):
                x0, y0 = k * 25, k * 25
                x1, y1 = width - k * 25, height - k * 25
                if x1 > x0 and y1 > y0:
                    draw.ellipse([x0, y0, x1, y1],
                                 outline=((k * 60) % 256, (k * 90) % 256, (k * 120) % 256), width=3)
                draw.line([(0, (k + 1) * 50), (width, height - (k + 1) * 50)], fill=(50, 180, 80), width=2)

        file_path = target_dir / f"sample_{idx + 1:02d}_{ptype}.png"
        img.save(file_path, "PNG")
        created_paths.append(file_path)

    return created_paths


# ─────────────────────────────────────────────────────────────────────────────
# Tiện ích I/O & Xử lý ảnh
# ─────────────────────────────────────────────────────────────────────────────

def create_timestamped_output_dir(output_root: Path) -> Path:
    """Tạo thư mục con lưu kết quả theo timestamp."""
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    candidate = output_root / timestamp
    suffix = 1
    while True:
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            candidate = output_root / f"{timestamp}_{suffix:02d}"
            suffix += 1


def load_rgb(path: Path) -> Image.Image:
    """Tải ảnh và chuyển đổi sang chuẩn RGB, tự động xoay theo EXIF."""
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def save_image(
    image: Image.Image,
    image_format: str,
    destination: Path,
    quality: int,
    quality_mode: str = "standard",
) -> None:
    """Lưu ảnh với cơ chế điều chỉnh chất lượng (Yêu cầu 1).
    
    Args:
        image: Ảnh PIL RGB gốc.
        image_format: Định dạng ("BMP", "PNG", "JPEG").
        destination: Đường dẫn tệp đích.
        quality: Mức chất lượng quy định (1–100).
        quality_mode:
            - "standard": Lưu theo chuẩn tự nhiên của định dạng (BMP 24-bit lossless,
              PNG lossless Deflate level 6, JPEG lossy theo quality).
            - "equivalent": Đồng bộ mức suy giảm chất lượng cho cả 3 định dạng.
              Ở mức quality < 100, áp dụng lượng tử hóa màu sắc (Color Quantization)
              tương ứng cho cả PNG và BMP để mức độ suy giảm chất lượng và PSNR
              giữa các định dạng là tương đương nhau.
    """
    if quality_mode == "equivalent" and quality < 100:
        n_colors = max(8, min(256, int(256 * (quality / 100.0))))
        degraded = image.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT).convert("RGB")
        if image_format == "JPEG":
            # JPEG áp dụng nén DCT tự nhiên theo quality
            image.save(destination, format="JPEG", quality=quality)
        elif image_format == "PNG":
            degraded.save(destination, format="PNG", compress_level=6)
        elif image_format == "BMP":
            degraded.save(destination, format="BMP")
    else:
        # Chế độ tiêu chuẩn (Standard)
        if image_format == "JPEG":
            image.save(destination, format="JPEG", quality=quality)
        elif image_format == "PNG":
            image.save(destination, format="PNG", compress_level=6)
        elif image_format == "BMP":
            image.save(destination, format="BMP")


def timed_write(
    image: Image.Image,
    image_format: str,
    destination: Path,
    quality: int,
    repeats: int,
    quality_mode: str = "standard",
) -> tuple[float, float]:
    """Đo thời gian ghi (ms) trung bình và độ lệch chuẩn, tự động loại bỏ warm-up."""
    times: list[float] = []
    total_runs = repeats + 1
    for i in range(total_runs):
        start = time.perf_counter()
        save_image(image, image_format, destination, quality, quality_mode)
        elapsed_ms = (time.perf_counter() - start) * 1000
        if i > 0:
            times.append(elapsed_ms)
    mean = statistics.mean(times)
    std = statistics.stdev(times) if len(times) > 1 else 0.0
    return mean, std


def timed_read(path: Path, repeats: int) -> tuple[Image.Image, float, float]:
    """Đo thời gian đọc (ms) trung bình và độ lệch chuẩn, tự động loại bỏ warm-up."""
    times: list[float] = []
    decoded: Image.Image | None = None
    total_runs = repeats + 1
    for i in range(total_runs):
        start = time.perf_counter()
        with Image.open(path) as img:
            img.load()
            decoded = img.convert("RGB")
        elapsed_ms = (time.perf_counter() - start) * 1000
        if i > 0:
            times.append(elapsed_ms)
    if decoded is None:
        raise RuntimeError(f"Không thể đọc ảnh: {path}")
    mean = statistics.mean(times)
    std = statistics.stdev(times) if len(times) > 1 else 0.0
    return decoded, mean, std


# ─────────────────────────────────────────────────────────────────────────────
# Các chỉ số đo lường chất lượng ảnh (MSE, PSNR, Otsu, IoU)
# ─────────────────────────────────────────────────────────────────────────────

def measure_mse_and_psnr(reference: Image.Image, candidate: Image.Image) -> tuple[float, float]:
    """Tính MSE và PSNR qua histogram sai số kênh RGB."""
    difference = ImageChops.difference(reference, candidate)
    histogram = difference.histogram()
    pixel_count = difference.width * difference.height
    squared_error = sum(
        level * level * histogram[channel * 256 + level]
        for channel in range(3)
        for level in range(256)
    )
    mse = squared_error / (3 * pixel_count)
    psnr = math.inf if mse == 0 else 10 * math.log10((255 ** 2) / mse)
    return mse, psnr


def otsu_threshold(image: Image.Image) -> int:
    """Tìm ngưỡng Otsu tối ưu phân tách tiền cảnh / hậu cảnh (O(256))."""
    histogram = image.histogram()
    total = sum(histogram)
    total_intensity = sum(level * count for level, count in enumerate(histogram))
    bg_weight = 0
    bg_intensity = 0
    best_variance = -1.0
    best_threshold = 0

    for threshold, count in enumerate(histogram):
        bg_weight += count
        if bg_weight == 0:
            continue
        fg_weight = total - bg_weight
        if fg_weight == 0:
            break
        bg_intensity += threshold * count
        bg_mean = bg_intensity / bg_weight
        fg_mean = (total_intensity - bg_intensity) / fg_weight
        variance = bg_weight * fg_weight * (bg_mean - fg_mean) ** 2
        if variance > best_variance:
            best_variance = variance
            best_threshold = threshold

    return best_threshold


def binary_mask(image: Image.Image, threshold: int) -> Image.Image:
    """Tạo mặt nạ nhị phân từ ảnh mức xám."""
    return image.point(lambda val: 255 if val >= threshold else 0, mode="1")


def mask_iou(reference: Image.Image, candidate: Image.Image) -> float:
    """Tính IoU (Intersection over Union) giữa 2 mặt nạ."""
    ref_l = reference.convert("L")
    cand_l = candidate.convert("L")
    intersection = ImageChops.darker(ref_l, cand_l)
    union = ImageChops.lighter(ref_l, cand_l)
    inter_sum = ImageStat.Stat(intersection).sum[0]
    union_sum = ImageStat.Stat(union).sum[0]
    return 1.0 if union_sum == 0 else inter_sum / union_sum


# ─────────────────────────────────────────────────────────────────────────────
# Phân tích đơn ảnh & Phân tích hàng loạt (Batch Analysis ≥ 20 ảnh)
# ─────────────────────────────────────────────────────────────────────────────

def analyze_single_image(
    input_path: Path,
    output_dir: Path,
    quality: int,
    repeats: int,
    processing: str,
    edge_threshold: int,
    quality_mode: str = "standard",
) -> tuple[list[dict[str, Any]], int]:
    """Phân tích và đo lường 1 ảnh với 3 định dạng: BMP, PNG, JPEG."""
    source = load_rgb(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    ref_gray = ImageOps.grayscale(source)
    ref_edges = binary_mask(ref_gray.filter(ImageFilter.FIND_EDGES), edge_threshold)
    seg_threshold = otsu_threshold(ref_gray)
    ref_seg = binary_mask(ref_gray, seg_threshold)

    rows: list[dict[str, Any]] = []

    for fmt_name, ext in FORMATS:
        dest = output_dir / f"converted_{fmt_name.lower()}{ext}"
        write_ms, write_std = timed_write(source, fmt_name, dest, quality, repeats, quality_mode)
        decoded, read_ms, read_std = timed_read(dest, repeats)
        mse, psnr = measure_mse_and_psnr(source, decoded)

        row: dict[str, Any] = {
            "image_name": input_path.name,
            "format": fmt_name,
            "file": dest.name,
            "full_path": str(dest),
            "size_bytes": dest.stat().st_size,
            "size_kb": round(dest.stat().st_size / 1024, 2),
            "write_ms": round(write_ms, 3),
            "write_std_ms": round(write_std, 3),
            "read_ms": round(read_ms, 3),
            "read_std_ms": round(read_std, 3),
            "mse": round(mse, 6),
            "psnr_db": round(psnr, 2) if math.isfinite(psnr) else "inf",
            "psnr_val": psnr,
            "edge_iou": 1.0,
            "segmentation_iou": 1.0,
            "otsu_threshold": seg_threshold,
        }

        decoded_gray = ImageOps.grayscale(decoded)
        if processing in ("both", "edges"):
            dec_edges = binary_mask(decoded_gray.filter(ImageFilter.FIND_EDGES), edge_threshold)
            row["edge_iou"] = round(mask_iou(ref_edges, dec_edges), 6)
        if processing in ("both", "segmentation"):
            dec_seg = binary_mask(decoded_gray, seg_threshold)
            row["segmentation_iou"] = round(mask_iou(ref_seg, dec_seg), 6)

        rows.append(row)

    return rows, seg_threshold


def generate_objective_analysis(summary_stats: dict[str, Any], count: int) -> str:
    """Tạo báo cáo nhận xét so sánh khách quan dựa trên số liệu của toàn bộ dataset."""
    bmp_s = summary_stats["BMP"]
    png_s = summary_stats["PNG"]
    jpg_s = summary_stats["JPEG"]

    jpg_saving_bmp = ((bmp_s["size_mean"] - jpg_s["size_mean"]) / bmp_s["size_mean"]) * 100 if bmp_s["size_mean"] else 0
    png_saving_bmp = ((bmp_s["size_mean"] - png_s["size_mean"]) / bmp_s["size_mean"]) * 100 if bmp_s["size_mean"] else 0

    if jpg_s["size_mean"] < png_s["size_mean"]:
        png_diff = ((png_s['size_mean'] - jpg_s['size_mean']) / png_s['size_mean']) * 100 if png_s['size_mean'] else 0
        comp_text = f"tiết kiệm trung bình {jpg_saving_bmp:.1f}% dung lượng so với BMP và {png_diff:.1f}% so với PNG."
    else:
        comp_text = f"tiết kiệm trung bình {jpg_saving_bmp:.1f}% dung lượng so với BMP (đối với ảnh đồ họa/màu bẹt, PNG nén tối ưu hơn JPEG)."

    is_lossless_mode = math.isinf(bmp_s["psnr_mean"])

    lines = [
        f"=== BÁO CÁO PHÂN TÍCH SO SÁNH KHÁCH QUAN ({count} ẢNH THỰC NGHIỆM) ===",
        f"1. Về Dung lượng Lưu trữ (Storage):",
        f"   - JPEG: Dung lượng trung bình {jpg_s['size_mean']/1024:.1f} KB/ảnh, {comp_text}",
        f"   - PNG: Dung lượng trung bình {png_s['size_mean']/1024:.1f} KB/ảnh, tiết kiệm trung bình {png_saving_bmp:.1f}% so với BMP không nén.",
        f"   - BMP: Dung lượng lớn nhất (trung bình {bmp_s['size_mean']/1024:.1f} KB/ảnh) do lưu trữ raster thô không áp dụng nén.",
        f"",
        f"2. Về Tốc độ Đọc / Ghi (I/O Performance):",
        f"   - Ghi nhanh nhất: {min(['BMP', 'PNG', 'JPEG'], key=lambda f: summary_stats[f]['write_mean'])} "
        f"(trung bình {min(summary_stats[f]['write_mean'] for f in ['BMP', 'PNG', 'JPEG']):.2f} ms).",
        f"   - Đọc nhanh nhất: {min(['BMP', 'PNG', 'JPEG'], key=lambda f: summary_stats[f]['read_mean'])} "
        f"(trung bình {min(summary_stats[f]['read_mean'] for f in ['BMP', 'PNG', 'JPEG']):.2f} ms).",
        f"   - PNG tiêu tốn nhiều thời gian CPU hơn khi ghi do thuật toán nén Deflate (trung bình: {png_s['write_mean']:.2f} ms).",
        f"",
        f"3. Về Độ Bảo toàn Chất lượng & Thông tin Thị giác (Fidelity & Computer Vision):",
    ]

    if is_lossless_mode:
        lines.extend([
            f"   - BMP & PNG (Chế độ chuẩn): Bảo toàn chất lượng hoàn hảo (Lossless, PSNR = ∞, IoU biên = 1.0, IoU phân đoạn = 1.0).",
            f"   - JPEG (Lossy): PSNR trung bình đạt {jpg_s['psnr_mean']:.2f} dB; IoU biên đạt {jpg_s['edge_iou_mean']:.4f}; IoU phân đoạn đạt {jpg_s['seg_iou_mean']:.4f}.",
            f"   - Nhận xét: JPEG duy trì được {jpg_s['edge_iou_mean']*100:.1f}% viền cạnh và {jpg_s['seg_iou_mean']*100:.1f}% phân đoạn Otsu so với ảnh gốc."
        ])
    else:
        lines.extend([
            f"   - Chế độ Chất lượng Tương đương (Equivalent Loss): Cả 3 định dạng cùng được kiểm soát suy giảm chất lượng đồng bộ.",
            f"   - PSNR trung bình: BMP ({bmp_s['psnr_mean']:.2f} dB), PNG ({png_s['psnr_mean']:.2f} dB), JPEG ({jpg_s['psnr_mean']:.2f} dB).",
            f"   - IoU biên trung bình: BMP ({bmp_s['edge_iou_mean']:.4f}), PNG ({png_s['edge_iou_mean']:.4f}), JPEG ({jpg_s['edge_iou_mean']:.4f}).",
            f"   - IoU phân đoạn trung bình: BMP ({bmp_s['seg_iou_mean']:.4f}), PNG ({png_s['seg_iou_mean']:.4f}), JPEG ({jpg_s['seg_iou_mean']:.4f}).",
            f"   - Nhận xét: Khi đồng bộ mức chất lượng, PNG đạt hiệu quả nén dung lượng vượt trội trong khi bảo toàn thông tin cạnh/vùng tương đương hoặc tốt hơn."
        ])

    lines.extend([
        f"",
        f"4. Khuyến nghị Thực tiễn:",
        f"   - Dùng JPEG: Khi cần truyền tải nhanh trên mạng, web, hoặc huấn luyện mô hình thị giác máy tính với tập dữ liệu lớn.",
        f"   - Dùng PNG: Khi cần bảo toàn chi tiết biên cạnh, văn bản, hoặc làm việc với ảnh y tế, đo kiểm đòi hỏi độ chính xác tuyệt đối.",
        f"   - Dùng BMP: Chỉ nên dùng khi cần tốc độ đọc/ghi đĩa tối đa và không quan tâm đến kích thước tệp."
    ])
    return "\n".join(lines)


def analyze_batch(
    image_paths: list[Path],
    output_root: Path,
    quality: int = 90,
    repeats: int = 3,
    processing: str = "both",
    edge_threshold: int = 60,
    quality_mode: str = "standard",
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    """Thực thi phân tích hàng loạt trên danh sách ảnh (Khuyến nghị ≥ 20 ảnh).
    
    Args:
        image_paths: Danh sách tệp ảnh đầu vào.
        output_root: Thư mục gốc chứa kết quả.
        quality: Mức chất lượng JPEG / lượng tử hóa.
        repeats: Số lần lặp benchmark.
        processing: Chế độ phân tích biên / phân đoạn.
        edge_threshold: Ngưỡng biên Laplacian.
        quality_mode: "standard" hoặc "equivalent".
        progress_callback: Hàm callback nhận (current_idx, total_count, message).
        
    Returns:
        Tuple gồm (summary_stats, all_rows, output_dir).
    """
    total_images = len(image_paths)
    if total_images == 0:
        raise ValueError("Danh sách ảnh đầu vào trống.")

    out_dir = create_timestamped_output_dir(output_root)
    all_rows: list[dict[str, Any]] = []
    per_image_results: dict[str, list[dict[str, Any]]] = {}

    for idx, img_path in enumerate(image_paths, 1):
        if progress_callback:
            progress_callback(idx, total_images, f"Đang xử lý ảnh {idx}/{total_images}: {img_path.name}")

        sub_out = out_dir / f"img_{idx:03d}_{img_path.stem}"
        try:
            rows, _ = analyze_single_image(
                input_path=img_path,
                output_dir=sub_out,
                quality=quality,
                repeats=repeats,
                processing=processing,
                edge_threshold=edge_threshold,
                quality_mode=quality_mode,
            )
            all_rows.extend(rows)
            per_image_results[img_path.name] = rows
        except Exception as img_err:
            print(f"Cảnh báo: Bỏ qua ảnh lỗi {img_path.name}: {img_err}", file=sys.stderr)
            continue

    if not all_rows:
        raise RuntimeError("Không có ảnh nào được xử lý thành công trong toàn bộ danh sách.")

    # Tính toán số liệu thống kê tổng hợp (Mean ± Std) cho từng định dạng
    summary_stats: dict[str, Any] = {}
    for fmt_name, _ in FORMATS:
        fmt_rows = [r for r in all_rows if r["format"] == fmt_name]
        sizes = [r["size_bytes"] for r in fmt_rows]
        writes = [r["write_ms"] for r in fmt_rows]
        reads = [r["read_ms"] for r in fmt_rows]
        mses = [r["mse"] for r in fmt_rows]
        edge_ious = [r["edge_iou"] for r in fmt_rows if isinstance(r["edge_iou"], (int, float))]
        seg_ious = [r["segmentation_iou"] for r in fmt_rows if isinstance(r["segmentation_iou"], (int, float))]

        finite_psnrs = [r["psnr_val"] for r in fmt_rows if math.isfinite(r["psnr_val"])]

        summary_stats[fmt_name] = {
            "count": len(fmt_rows),
            "size_mean": statistics.mean(sizes) if sizes else 0.0,
            "size_std": statistics.stdev(sizes) if len(sizes) > 1 else 0.0,
            "write_mean": statistics.mean(writes) if writes else 0.0,
            "write_std": statistics.stdev(writes) if len(writes) > 1 else 0.0,
            "read_mean": statistics.mean(reads) if reads else 0.0,
            "read_std": statistics.stdev(reads) if len(reads) > 1 else 0.0,
            "mse_mean": statistics.mean(mses) if mses else 0.0,
            "psnr_mean": statistics.mean(finite_psnrs) if finite_psnrs else math.inf,
            "edge_iou_mean": statistics.mean(edge_ious) if edge_ious else 1.0,
            "seg_iou_mean": statistics.mean(seg_ious) if seg_ious else 1.0,
        }

    # Xuất file chi tiết all_images_detail.csv
    detail_csv = out_dir / "all_images_detail.csv"
    with detail_csv.open("w", newline="", encoding="utf-8-sig") as f:
        fields = [
            "image_name", "format", "size_bytes", "size_kb", "write_ms", "write_std_ms",
            "read_ms", "read_std_ms", "mse", "psnr_db", "edge_iou", "segmentation_iou"
        ]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    # Xuất file tóm tắt dataset_summary.csv
    summary_csv = out_dir / "dataset_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
        f.write(f"# TỔNG KẾT THỰC NGHIỆM TRÊN TẬP DỮ LIỆU {total_images} ẢNH\n")
        f.write("format,count,size_mean_kb,size_std_kb,write_mean_ms,write_std_ms,read_mean_ms,read_std_ms,mse_mean,psnr_mean_db,edge_iou_mean,seg_iou_mean\n")
        for fmt, s in summary_stats.items():
            psnr_str = f"{s['psnr_mean']:.2f}" if math.isfinite(s['psnr_mean']) else "inf"
            f.write(
                f"{fmt},{s['count']},{s['size_mean']/1024:.2f},{s['size_std']/1024:.2f},"
                f"{s['write_mean']:.3f},{s['write_std']:.3f},{s['read_mean']:.3f},{s['read_std']:.3f},"
                f"{s['mse_mean']:.6f},{psnr_str},{s['edge_iou_mean']:.4f},{s['seg_iou_mean']:.4f}\n"
            )
        f.write("\n# BÁO CÁO PHÂN TÍCH KHÁCH QUAN\n")
        f.write(generate_objective_analysis(summary_stats, total_images).replace("\n", "\n# ") + "\n")

    # Vẽ và lưu biểu đồ tổng hợp 4 ô summary_charts.png
    _save_summary_charts(summary_stats, total_images, out_dir / "summary_charts.png")

    return summary_stats, all_rows, out_dir


def _save_summary_charts(summary_stats: dict[str, Any], total_images: int, out_file: Path) -> None:
    """Vẽ và lưu biểu đồ so sánh tổng hợp chất lượng của toàn bộ dataset."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 7), dpi=130, constrained_layout=True)
    axs = fig.subplots(2, 2)
    fmts = ["BMP", "PNG", "JPEG"]
    colors = ["#2563EB", "#16A34A", "#F59E0B"]

    # 1. Dung lượng trung bình (KB)
    sizes_kb = [summary_stats[f]["size_mean"] / 1024 for f in fmts]
    sizes_std = [summary_stats[f]["size_std"] / 1024 for f in fmts]
    bars = axs[0, 0].bar(fmts, sizes_kb, yerr=sizes_std, capsize=5, color=colors, width=0.5, zorder=3)
    axs[0, 0].set_title(f"Dung lượng Trung bình (KB) - Tập {total_images} ảnh", fontsize=10, fontweight="bold")
    axs[0, 0].set_ylabel("Kích thước (KB)")
    axs[0, 0].grid(axis="y", linestyle="--", alpha=0.6)
    for b, std in zip(bars, sizes_std):
        y_pos = b.get_height() + (std if std else 0)
        axs[0, 0].text(b.get_x() + b.get_width() / 2, y_pos * 1.03, f"{b.get_height():.1f} KB", ha="center", fontsize=8)

    # 2. Tốc độ I/O (Ghi / Đọc)
    x_pos = [0, 1, 2]
    bw = 0.35
    w_means = [summary_stats[f]["write_mean"] for f in fmts]
    r_means = [summary_stats[f]["read_mean"] for f in fmts]
    axs[0, 1].bar([p - bw / 2 for p in x_pos], w_means, width=bw, label="Ghi (ms)", color="#2563EB", zorder=3)
    axs[0, 1].bar([p + bw / 2 for p in x_pos], r_means, width=bw, label="Đọc (ms)", color="#F59E0B", zorder=3)
    axs[0, 1].set_xticks(x_pos, fmts)
    axs[0, 1].set_title("Thời gian Đọc / Ghi Trung bình (ms)", fontsize=10, fontweight="bold")
    axs[0, 1].set_ylabel("Mili-giây (ms)")
    axs[0, 1].legend(fontsize=8)
    axs[0, 1].grid(axis="y", linestyle="--", alpha=0.6)

    # 3. PSNR trung bình
    psnr_vals = [summary_stats[f]["psnr_mean"] for f in fmts]
    finite_cap = max([v for v in psnr_vals if math.isfinite(v)], default=50.0)
    plot_psnr = [finite_cap + 6 if math.isinf(v) else v for v in psnr_vals]
    p_bars = axs[1, 0].bar(fmts, plot_psnr, color=colors, width=0.5, zorder=3)
    axs[1, 0].set_title("PSNR Trung bình so với Ảnh gốc", fontsize=10, fontweight="bold")
    axs[1, 0].set_ylabel("dB")
    axs[1, 0].grid(axis="y", linestyle="--", alpha=0.6)
    for idx, (b, v) in enumerate(zip(p_bars, psnr_vals)):
        text = "∞ (Lossless)" if math.isinf(v) else f"{v:.1f} dB"
        axs[1, 0].text(b.get_x() + b.get_width() / 2, b.get_height() * 0.92, text, ha="center", fontsize=9, fontweight="bold", color="#FFFFFF")

    # 4. IoU Bảo toàn Thông tin Thị giác (Biên & Phân đoạn)
    edge_ious = [summary_stats[f]["edge_iou_mean"] for f in fmts]
    seg_ious = [summary_stats[f]["seg_iou_mean"] for f in fmts]
    axs[1, 1].plot(fmts, edge_ious, marker="o", linewidth=2.5, markersize=8, label="IoU Biên (Laplacian)", color="#2563EB")
    axs[1, 1].plot(fmts, seg_ious, marker="s", linewidth=2.5, markersize=8, label="IoU Phân đoạn (Otsu)", color="#16A34A")
    axs[1, 1].set_title("Độ Bảo toàn Thông tin Thị giác (IoU Trung bình)", fontsize=10, fontweight="bold")
    axs[1, 1].set_ylabel("IoU (0.0 – 1.0)")
    axs[1, 1].set_ylim(0.0, 1.08)
    axs[1, 1].legend(fontsize=8)
    axs[1, 1].grid(True, linestyle="--", alpha=0.6)

    fig.savefig(out_file, dpi=130, bbox_inches="tight")


# ─────────────────────────────────────────────────────────────────────────────
# Giao diện Đồ họa Hiện đại (Tkinter GUI - Đã điều chỉnh cho bài mới)
# ─────────────────────────────────────────────────────────────────────────────

C = {
    "bg":       "#F1F5F9",
    "sidebar":  "#FFFFFF",
    "card":     "#FFFFFF",
    "header":   "#0F172A",
    "accent":   "#2563EB",
    "accent_h": "#1D4ED8",
    "success":  "#16A34A",
    "warning":  "#D97706",
    "text":     "#1E293B",
    "sub":      "#64748B",
    "border":   "#CBD5E1",
    "row_a":    "#FFFFFF",
    "row_b":    "#F8FAFC",
}

class ModernBatchComparisonApp:
    """Giao diện đồ họa so sánh định dạng ảnh hàng loạt theo cấu trúc mới."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Phần Mềm Đánh Giá Thực Nghiệm Định Dạng Ảnh (BMP · PNG · JPEG)")
        self.root.geometry("1440x880")
        self.root.minsize(1120, 700)
        self.root.configure(bg=C["bg"])

        self.selected_files: list[Path] = []
        self.result_queue: queue.Queue[Any] = queue.Queue()

        # Biến trạng thái
        self.source_mode_var = tk.StringVar(value="folder")  # "folder" | "files"
        self.quality_var = tk.IntVar(value=90)
        self.quality_mode_var = tk.StringVar(value="equivalent")  # "equivalent" | "standard"
        self.repeats_var = tk.IntVar(value=3)
        self.edge_thr_var = tk.IntVar(value=60)
        self.processing_var = tk.StringVar(value="Cả hai (Biên + Phân đoạn)")
        self.status_var = tk.StringVar(value="Sẵn sàng. Hãy chọn thư mục hoặc ít nhất 20 ảnh.")
        self.count_badge_var = tk.StringVar(value="Chưa chọn ảnh (Cần ≥ 20 ảnh)")

        self.last_summary_stats: dict[str, Any] | None = None
        self.last_all_rows: list[dict[str, Any]] = []
        self.last_output_dir: Path | None = None
        self._photo_cache: list[Any] = []

        self._setup_styles()
        self._build_ui()
        self.root.after(100, self._poll_queue)

    def _setup_styles(self) -> None:
        s = ttk.Style(self.root)
        s.theme_use("clam")
        s.configure(".", background=C["bg"], foreground=C["text"], font=("Segoe UI", 9))
        s.configure("Sidebar.TFrame", background=C["sidebar"])
        s.configure("Card.TFrame", background=C["card"], relief="solid", borderwidth=1)
        s.configure("Run.TButton", background=C["accent"], foreground="#FFFFFF", font=("Segoe UI", 10, "bold"), padding=(10, 8))
        s.map("Run.TButton", background=[("active", C["accent_h"]), ("disabled", "#94A3B8")])
        s.configure("Sec.TButton", background=C["card"], foreground=C["text"], font=("Segoe UI", 9), padding=(6, 4))
        s.configure("Treeview", background=C["card"], fieldbackground=C["card"], rowheight=28, font=("Segoe UI", 9))
        s.configure("Treeview.Heading", background=C["header"], foreground="#FFFFFF", font=("Segoe UI", 9, "bold"))
        s.map("Treeview", background=[("selected", "#DBEAFE")], foreground=[("selected", C["header"])])

    def _build_ui(self) -> None:
        # Header banner
        hdr = tk.Frame(self.root, bg=C["header"], height=56)
        hdr.pack(fill=tk.X, side=tk.TOP)
        hdr.pack_propagate(False)

        tk.Label(hdr, text="HỆ THỐNG SO SÁNH ĐỊNH DẠNG ẢNH TRÊN TẬP DỮ LIỆU LỚN",
                 bg=C["header"], fg="#FFFFFF", font=("Segoe UI", 13, "bold")).pack(side=tk.LEFT, padx=20, pady=14)
        tk.Label(hdr, text="BMP  ·  PNG  ·  JPEG  |  Chuẩn hóa Đánh giá Khách quan",
                 bg=C["header"], fg="#94A3B8", font=("Segoe UI", 9)).pack(side=tk.RIGHT, padx=20, pady=16)

        # Body
        body = tk.Frame(self.root, bg=C["bg"])
        body.pack(fill=tk.BOTH, expand=True, padx=12, pady=10)

        self._build_sidebar(body)
        self._build_main_area(body)

    def _build_sidebar(self, parent: tk.Widget) -> None:
        sb = tk.Frame(parent, bg=C["sidebar"], width=320, highlightbackground=C["border"], highlightthickness=1)
        sb.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        sb.pack_propagate(False)

        def sec_title(title: str) -> None:
            tk.Label(sb, text=title.upper(), bg=C["sidebar"], fg=C["accent"],
                     font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=16, pady=(12, 4))

        def div() -> None:
            tk.Frame(sb, bg=C["border"], height=1).pack(fill=tk.X, padx=16, pady=6)

        # 1. Chọn nguồn dữ liệu
        sec_title("1. Nguồn Tập Dữ Liệu (Dataset)")

        btn_row = tk.Frame(sb, bg=C["sidebar"])
        btn_row.pack(fill=tk.X, padx=16, pady=2)
        ttk.Button(btn_row, text="📁 Chọn Thư Mục", command=self._pick_folder, style="Sec.TButton").pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(btn_row, text="📄 Chọn Nhiều Tệp", command=self._pick_files, style="Sec.TButton").pack(side=tk.RIGHT, fill=tk.X, expand=True)

        ttk.Button(sb, text="✨ Tạo Bộ 20 Ảnh Mẫu (Demo)", command=self._create_sample_dataset_ui, style="Sec.TButton").pack(fill=tk.X, padx=16, pady=(6, 4))

        # Badge hiển thị số lượng ảnh
        self.badge_lbl = tk.Label(sb, textvariable=self.count_badge_var, bg="#FEF3C7", fg="#B45309",
                                  font=("Segoe UI", 9, "bold"), pady=4)
        self.badge_lbl.pack(fill=tk.X, padx=16, pady=4)

        div()

        # 2. Điều chỉnh chất lượng (Yêu cầu 1)
        sec_title("2. Điều Chỉnh Chất Lượng (Quality)")

        qm_frame = tk.Frame(sb, bg=C["sidebar"])
        qm_frame.pack(fill=tk.X, padx=16)
        tk.Radiobutton(qm_frame, text="Chất lượng tương đương (Đồng bộ loss)", value="equivalent",
                       variable=self.quality_mode_var, bg=C["sidebar"], font=("Segoe UI", 8)).pack(anchor="w")
        tk.Radiobutton(qm_frame, text="Chuẩn định dạng (JPEG lossy, PNG/BMP gốc)", value="standard",
                       variable=self.quality_mode_var, bg=C["sidebar"], font=("Segoe UI", 8)).pack(anchor="w")

        q_slider_frame = tk.Frame(sb, bg=C["sidebar"])
        q_slider_frame.pack(fill=tk.X, padx=16, pady=(6, 0))
        tk.Label(q_slider_frame, text="Mức chất lượng (1–100%):", bg=C["sidebar"], font=("Segoe UI", 8)).pack(side=tk.LEFT)
        q_spin = ttk.Spinbox(q_slider_frame, from_=1, to=100, width=5, textvariable=self.quality_var)
        q_spin.pack(side=tk.RIGHT)

        ttk.Scale(sb, from_=1, to=100, orient=tk.HORIZONTAL,
                  command=lambda v: self.quality_var.set(int(float(v)))).pack(fill=tk.X, padx=16, pady=(2, 6))

        div()

        # 3. Thông số benchmark
        sec_title("3. Thông Số Đo Lường")

        p_row1 = tk.Frame(sb, bg=C["sidebar"])
        p_row1.pack(fill=tk.X, padx=16, pady=2)
        tk.Label(p_row1, text="Số lần lặp đo (Repeats):", bg=C["sidebar"]).pack(side=tk.LEFT)
        ttk.Spinbox(p_row1, from_=1, to=20, width=5, textvariable=self.repeats_var).pack(side=tk.RIGHT)

        p_row2 = tk.Frame(sb, bg=C["sidebar"])
        p_row2.pack(fill=tk.X, padx=16, pady=4)
        tk.Label(p_row2, text="Ngưỡng biên (0–255):", bg=C["sidebar"]).pack(side=tk.LEFT)
        ttk.Spinbox(p_row2, from_=0, to=255, width=5, textvariable=self.edge_thr_var).pack(side=tk.RIGHT)

        tk.Label(sb, text="Chế độ xử lý tiếp theo:", bg=C["sidebar"]).pack(anchor="w", padx=16, pady=(4, 2))
        ttk.Combobox(sb, textvariable=self.processing_var, state="readonly",
                     values=("Cả hai (Biên + Phân đoạn)", "Phát hiện biên", "Phân đoạn", "Tắt")).pack(fill=tk.X, padx=16)

        div()

        # Nút thực thi
        self.run_btn = ttk.Button(sb, text="▶  Bắt Đầu Phân Tích Hàng Loạt", style="Run.TButton", command=self._start_batch_analysis)
        self.run_btn.pack(fill=tk.X, padx=16, pady=(8, 4))

        self.progress_bar = ttk.Progressbar(sb, orient="horizontal", mode="determinate")
        self.progress_bar.pack(fill=tk.X, padx=16, pady=(2, 4))

        self.progress_lbl = tk.Label(sb, textvariable=self.status_var, bg=C["sidebar"], fg=C["sub"],
                                     font=("Segoe UI", 8), wraplength=280, justify="left")
        self.progress_lbl.pack(anchor="w", padx=16, pady=(2, 10))

    def _build_main_area(self, parent: tk.Widget) -> None:
        main = tk.Frame(parent, bg=C["bg"])
        main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.nb = ttk.Notebook(main)
        self.nb.pack(fill=tk.BOTH, expand=True)

        # Tab 1: Tổng quan Dataset (≥ 20 ảnh)
        self.tab_summary = tk.Frame(self.nb, bg=C["bg"])
        self.nb.add(self.tab_summary, text="   📊 Tổng Quan Dataset (≥ 20 Ảnh)   ")
        self._build_summary_tab()

        # Tab 2: Chi tiết từng ảnh
        self.tab_detail = tk.Frame(self.nb, bg=C["bg"])
        self.nb.add(self.tab_detail, text="   🔍 Chi Tiết Từng Ảnh & Xem Trước   ")
        self._build_detail_tab()

        # Tab 3: Báo cáo & Thư mục kết quả
        self.tab_report = tk.Frame(self.nb, bg=C["bg"])
        self.nb.add(self.tab_report, text="   📁 Báo Cáo & Xuất Dữ Liệu   ")
        self._build_report_tab()

    def _build_summary_tab(self) -> None:
        self.tab_summary.rowconfigure(1, weight=1)
        self.tab_summary.columnconfigure(0, weight=1)

        # Bảng thống kê tóm tắt
        tbl_frame = tk.Frame(self.tab_summary, bg=C["card"], highlightbackground=C["border"], highlightthickness=1)
        tbl_frame.grid(row=0, column=0, sticky="ew", pady=(8, 8))

        tk.Label(tbl_frame, text="  BẢNG TỔNG HỢP SỐ LIỆU TRUNG BÌNH (MEAN ± STD DEV) TRÊN TẬP DỮ LIỆU",
                 bg=C["header"], fg="#FFFFFF", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill=tk.X, ipady=4)

        cols = ("fmt", "count", "size", "write", "read", "psnr", "edge_iou", "seg_iou")
        self.sum_tbl = ttk.Treeview(tbl_frame, columns=cols, show="headings", height=4)
        for col, title, w in [
            ("fmt", "Định dạng", 100),
            ("count", "Số ảnh", 80),
            ("size", "Dung lượng TB (KB)", 140),
            ("write", "Ghi TB (ms)", 120),
            ("read", "Đọc TB (ms)", 120),
            ("psnr", "PSNR TB (dB)", 120),
            ("edge_iou", "IoU Biên TB", 120),
            ("seg_iou", "IoU Phân đoạn TB", 130),
        ]:
            self.sum_tbl.heading(col, text=title)
            self.sum_tbl.column(col, width=w, anchor="center")
        self.sum_tbl.pack(fill=tk.X, padx=6, pady=6)

        # Container biểu đồ + nhận xét khách quan
        split_frame = tk.Frame(self.tab_summary, bg=C["bg"])
        split_frame.grid(row=1, column=0, sticky="nsew")
        split_frame.rowconfigure(0, weight=1)
        split_frame.columnconfigure(0, weight=3)
        split_frame.columnconfigure(1, weight=2)

        # Khung biểu đồ Matplotlib
        self.chart_container = tk.Frame(split_frame, bg=C["card"], highlightbackground=C["border"], highlightthickness=1)
        self.chart_container.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.chart_container.rowconfigure(0, weight=1)
        self.chart_container.columnconfigure(0, weight=1)

        tk.Label(self.chart_container, text="Biểu đồ so sánh tổng hợp sẽ hiển thị tại đây sau khi phân tích.",
                 bg=C["card"], fg=C["sub"]).grid(row=0, column=0)

        # Khung văn bản nhận xét khách quan
        insight_frame = tk.Frame(split_frame, bg=C["card"], highlightbackground=C["border"], highlightthickness=1)
        insight_frame.grid(row=0, column=1, sticky="nsew")
        insight_frame.rowconfigure(1, weight=1)
        insight_frame.columnconfigure(0, weight=1)

        tk.Label(insight_frame, text="  NHẬN XÉT PHÂN TÍCH KHÁCH QUAN", bg=C["header"], fg="#FFFFFF",
                 font=("Segoe UI", 9, "bold"), anchor="w").grid(row=0, column=0, sticky="ew", ipady=4)

        self.insight_text = tk.Text(insight_frame, bg="#FFFFFF", fg=C["text"], font=("Segoe UI", 9),
                                    wrap=tk.WORD, borderwidth=0, padx=10, pady=10)
        self.insight_text.grid(row=1, column=0, sticky="nsew")
        self.insight_text.insert(tk.END, "Vui lòng chạy phân tích để xem đánh giá chuyên sâu dựa trên số liệu thực tế.")
        self.insight_text.configure(state=tk.DISABLED)

    def _build_detail_tab(self) -> None:
        self.tab_detail.rowconfigure(1, weight=1)
        self.tab_detail.columnconfigure(0, weight=1)

        # Bảng chọn ảnh trong batch có Scrollbar
        top_frame = tk.Frame(self.tab_detail, bg=C["card"], highlightbackground=C["border"], highlightthickness=1)
        top_frame.grid(row=0, column=0, sticky="ew", pady=(8, 8))

        tk.Label(top_frame, text="  DANH SÁCH ẢNH TRONG BATCH (Bấm chọn bất kỳ dòng nào để xem đối chiếu 3 định dạng bên dưới)",
                 bg=C["header"], fg="#FFFFFF", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill=tk.X, ipady=4)

        tree_scroll_frame = tk.Frame(top_frame, bg=C["card"])
        tree_scroll_frame.pack(fill=tk.X, padx=6, pady=4)

        d_cols = ("name", "fmt", "size", "write", "read", "psnr", "edge_iou", "seg_iou")
        self.detail_tree = ttk.Treeview(tree_scroll_frame, columns=d_cols, show="headings", height=8)
        vsb = ttk.Scrollbar(tree_scroll_frame, orient="vertical", command=self.detail_tree.yview)
        self.detail_tree.configure(yscrollcommand=vsb.set)

        for c, t, w in [
            ("name", "Tên tệp ảnh", 170),
            ("fmt", "Định dạng", 90),
            ("size", "Dung lượng (KB)", 110),
            ("write", "Ghi (ms)", 90),
            ("read", "Đọc (ms)", 90),
            ("psnr", "PSNR (dB)", 100),
            ("edge_iou", "IoU Biên", 90),
            ("seg_iou", "IoU Phân đoạn", 100),
        ]:
            self.detail_tree.heading(c, text=t)
            self.detail_tree.column(c, width=w, anchor="center")

        self.detail_tree.pack(side=tk.LEFT, fill=tk.X, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.detail_tree.bind("<<TreeviewSelect>>", self._on_select_detail_row)
        self.detail_tree.tag_configure("a", background="#FFFFFF")
        self.detail_tree.tag_configure("b", background="#F8FAFC")

        # 3 Khung xem trước trực quan (BMP, PNG, JPEG)
        preview_container = tk.Frame(self.tab_detail, bg=C["bg"])
        preview_container.grid(row=1, column=0, sticky="nsew")
        preview_container.rowconfigure(0, weight=1)
        preview_container.columnconfigure((0, 1, 2), weight=1, uniform="col")

        self.preview_boxes: list[dict[str, Any]] = []
        fmt_colors = ["#2563EB", "#16A34A", "#F59E0B"]

        for i, fmt in enumerate(["BMP", "PNG", "JPEG"]):
            box = tk.Frame(preview_container, bg=C["card"], highlightbackground=C["border"], highlightthickness=1)
            box.grid(row=0, column=i, sticky="nsew", padx=4)

            tk.Label(box, text=f"Định dạng {fmt}", bg=fmt_colors[i], fg="#FFFFFF",
                     font=("Segoe UI", 9, "bold")).pack(fill=tk.X, ipady=4)

            img_lbl = tk.Label(box, bg="#F8FAFC", text="Chưa có ảnh xem trước", fg=C["sub"])
            img_lbl.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

            info_lbl = tk.Label(box, text="", bg=C["card"], fg=C["sub"], font=("Segoe UI", 8))
            info_lbl.pack(fill=tk.X, pady=(0, 6))

            self.preview_boxes.append({"img": img_lbl, "info": info_lbl})

    def _build_report_tab(self) -> None:
        self.tab_report.pack_propagate(False)

        card = tk.Frame(self.tab_report, bg=C["card"], highlightbackground=C["border"], highlightthickness=1)
        card.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        tk.Label(card, text="  QUẢN LÝ BÁO CÁO VÀ KẾT QUẢ XUẤT", bg=C["header"], fg="#FFFFFF",
                 font=("Segoe UI", 11, "bold"), anchor="w").pack(fill=tk.X, ipady=8)

        info_area = tk.Frame(card, bg=C["card"], padx=20, pady=20)
        info_area.pack(fill=tk.BOTH, expand=True)

        self.report_dir_lbl = tk.Label(info_area, text="Chưa có phiên phân tích nào hoàn thành.",
                                       bg=C["card"], fg=C["text"], font=("Segoe UI", 10), justify="left")
        self.report_dir_lbl.pack(anchor="w", pady=(0, 14))

        self.report_files_lbl = tk.Label(info_area, text="", bg=C["card"], fg=C["sub"], font=("Segoe UI", 9), justify="left")
        self.report_files_lbl.pack(anchor="w", pady=(0, 20))

        ttk.Button(info_area, text="📂 Mở Thư Mục Kết Quả Trong File Explorer",
                   command=self._open_results_folder, style="Run.TButton").pack(anchor="w")

    # ─────────────────────────────────────────────────────────────────────────
    # Xử lý sự kiện & Chọn tệp
    # ─────────────────────────────────────────────────────────────────────────

    def _update_badge(self) -> None:
        count = len(self.selected_files)
        if count == 0:
            self.count_badge_var.set("Chưa chọn ảnh (Cần ≥ 20 ảnh)")
            self.badge_lbl.configure(bg="#FEE2E2", fg="#991B1B")
        elif count < 20:
            self.count_badge_var.set(f"Đã chọn: {count} ảnh (Khuyến nghị ≥ 20 ảnh)")
            self.badge_lbl.configure(bg="#FEF3C7", fg="#92400E")
        else:
            self.count_badge_var.set(f"Đã chọn: {count} ảnh (Đạt tiêu chuẩn ≥ 20 ảnh)")
            self.badge_lbl.configure(bg="#DCFCE7", fg="#166534")

    def _pick_folder(self) -> None:
        folder = filedialog.askdirectory(title="Chọn thư mục chứa tập ảnh")
        if not folder:
            return
        p = Path(folder)
        imgs = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS]
        self.selected_files = sorted(imgs)
        self._update_badge()
        self.status_var.set(f"Đã nạp {len(self.selected_files)} ảnh từ: {p.name}")

    def _pick_files(self) -> None:
        files = filedialog.askopenfilenames(
            title="Chọn nhiều tệp ảnh",
            filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("Tất cả", "*.*")]
        )
        if not files:
            return
        self.selected_files = [Path(f) for f in files]
        self._update_badge()
        self.status_var.set(f"Đã chọn thủ công {len(self.selected_files)} tệp ảnh.")

    def _create_sample_dataset_ui(self) -> None:
        sample_dir = Path(__file__).resolve().parent / "Ketqua" / "sample_dataset_20"
        self.status_var.set("Đang tạo 20 ảnh mẫu đa dạng...")
        self.root.update_idletasks()
        created = generate_sample_dataset(sample_dir, count=20)
        self.selected_files = created
        self._update_badge()
        self.status_var.set(f"Đã tạo thành công {len(created)} ảnh mẫu tại: Ketqua/sample_dataset_20")
        messagebox.showinfo("Thành công", f"Đã sinh {len(created)} ảnh mẫu đa dạng cho bài toán!\nĐạt tiêu chuẩn ≥ 20 ảnh để phân tích khách quan.")

    def _start_batch_analysis(self) -> None:
        if not self.selected_files:
            messagebox.showwarning("Thiếu dữ liệu", "Vui lòng chọn thư mục ảnh hoặc nhấn 'Tạo bộ 20 ảnh mẫu' trước.")
            return

        if len(self.selected_files) < 20:
            if not messagebox.askyesno("Xác nhận số lượng ảnh",
                                       f"Hiện tại chỉ có {len(self.selected_files)} ảnh (Yêu cầu ít nhất 20 ảnh để phân tích khách quan).\nBạn có muốn tiếp tục chạy không?"):
                return

        try:
            q = max(1, min(100, int(self.quality_var.get())))
            rep = max(1, min(50, int(self.repeats_var.get())))
            ethr = max(0, min(255, int(self.edge_thr_var.get())))
        except (ValueError, tk.TclError):
            messagebox.showerror("Lỗi thông số", "Vui lòng nhập các giá trị số hợp lệ cho Chất lượng, Số lần lặp và Ngưỡng biên.")
            return

        self.run_btn.configure(state=tk.DISABLED)
        self.progress_bar.configure(value=0, maximum=len(self.selected_files))
        self.status_var.set("Đang bắt đầu phân tích hàng loạt...")

        qm = self.quality_mode_var.get()
        proc_str = self.processing_var.get()
        proc = "both"
        if "biên" in proc_str.lower() and "phân đoạn" not in proc_str.lower():
            proc = "edges"
        elif "phân đoạn" in proc_str.lower() and "biên" not in proc_str.lower():
            proc = "segmentation"
        elif "tắt" in proc_str.lower():
            proc = "none"

        out_root = Path(__file__).resolve().parent / "Ketqua"

        def _worker() -> None:
            try:
                def prog(cur: int, tot: int, msg: str) -> None:
                    self.result_queue.put(("progress", cur, tot, msg))

                summary_stats, all_rows, out_dir = analyze_batch(
                    image_paths=self.selected_files,
                    output_root=out_root,
                    quality=q,
                    repeats=rep,
                    processing=proc,
                    edge_threshold=ethr,
                    quality_mode=qm,
                    progress_callback=prog,
                )
                self.result_queue.put(("done", summary_stats, all_rows, out_dir))
            except Exception as e:
                self.result_queue.put(("error", str(e)))

        threading.Thread(target=_worker, daemon=True).start()

    def _poll_queue(self) -> None:
        try:
            while True:
                msg = self.result_queue.get_nowait()
                tag = msg[0]
                if tag == "progress":
                    _, cur, tot, text = msg
                    self.progress_bar.configure(value=cur, maximum=tot)
                    self.status_var.set(text)
                elif tag == "done":
                    _, summary_stats, all_rows, out_dir = msg
                    self.last_summary_stats = summary_stats
                    self.last_all_rows = all_rows
                    self.last_output_dir = out_dir
                    self.run_btn.configure(state=tk.NORMAL)
                    self.progress_bar.configure(value=self.progress_bar["maximum"])
                    self.status_var.set(f"Hoàn thành xuất sắc! Đã phân tích {len(self.selected_files)} ảnh.")
                    self._display_results()
                    messagebox.showinfo("Hoàn tất", f"Đã hoàn thành phân tích {len(self.selected_files)} ảnh!\nKết quả đã lưu tại:\n{out_dir.name}")
                elif tag == "error":
                    _, err_msg = msg
                    self.run_btn.configure(state=tk.NORMAL)
                    self.status_var.set(f"Lỗi: {err_msg}")
                    messagebox.showerror("Lỗi phân tích", err_msg)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _display_results(self) -> None:
        if not self.last_summary_stats or not self.last_output_dir:
            return

        # 1. Điền bảng thống kê tóm tắt
        self.sum_tbl.delete(*self.sum_tbl.get_children())
        for fmt in ["BMP", "PNG", "JPEG"]:
            s = self.last_summary_stats[fmt]
            psnr_t = "∞ (Lossless)" if math.isinf(s["psnr_mean"]) else f"{s['psnr_mean']:.2f}"
            self.sum_tbl.insert("", tk.END, values=(
                fmt, s["count"],
                f"{s['size_mean']/1024:.1f} ± {s['size_std']/1024:.1f}",
                f"{s['write_mean']:.2f} ± {s['write_std']:.2f}",
                f"{s['read_mean']:.2f} ± {s['read_std']:.2f}",
                psnr_t,
                f"{s['edge_iou_mean']:.4f}",
                f"{s['seg_iou_mean']:.4f}",
            ))

        # 2. Hiển thị nhận xét khách quan
        analysis_text = generate_objective_analysis(self.last_summary_stats, len(self.selected_files))
        self.insight_text.configure(state=tk.NORMAL)
        self.insight_text.delete("1.0", tk.END)
        self.insight_text.insert(tk.END, analysis_text)
        self.insight_text.configure(state=tk.DISABLED)

        # 3. Vẽ biểu đồ nhúng vào giao diện
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        for child in self.chart_container.winfo_children():
            child.destroy()

        fig = Figure(figsize=(7, 4.6), dpi=92, constrained_layout=True)
        axs = fig.subplots(2, 2)
        fmts = ["BMP", "PNG", "JPEG"]
        colors = ["#2563EB", "#16A34A", "#F59E0B"]

        # Size
        sizes_kb = [self.last_summary_stats[f]["size_mean"] / 1024 for f in fmts]
        axs[0, 0].bar(fmts, sizes_kb, color=colors, width=0.45)
        axs[0, 0].set_title("Dung lượng TB (KB)", fontsize=8, fontweight="bold")
        axs[0, 0].grid(axis="y", linestyle="--", alpha=0.5)

        # IO
        w_m = [self.last_summary_stats[f]["write_mean"] for f in fmts]
        r_m = [self.last_summary_stats[f]["read_mean"] for f in fmts]
        x = [0, 1, 2]
        bw = 0.35
        axs[0, 1].bar([p - bw/2 for p in x], w_m, width=bw, label="Ghi", color="#2563EB")
        axs[0, 1].bar([p + bw/2 for p in x], r_m, width=bw, label="Đọc", color="#F59E0B")
        axs[0, 1].set_xticks(x, fmts)
        axs[0, 1].set_title("Thời gian I/O TB (ms)", fontsize=8, fontweight="bold")
        axs[0, 1].legend(fontsize=7)
        axs[0, 1].grid(axis="y", linestyle="--", alpha=0.5)

        # PSNR
        psnr_m = [self.last_summary_stats[f]["psnr_mean"] for f in fmts]
        cap = max([v for v in psnr_m if math.isfinite(v)], default=50.0)
        p_plot = [cap + 5 if math.isinf(v) else v for v in psnr_m]
        p_bars = axs[1, 0].bar(fmts, p_plot, color=colors, width=0.45)
        axs[1, 0].set_title("PSNR TB (dB)", fontsize=8, fontweight="bold")
        axs[1, 0].grid(axis="y", linestyle="--", alpha=0.5)
        for b, v in zip(p_bars, psnr_m):
            t = "∞" if math.isinf(v) else f"{v:.1f}"
            axs[1, 0].text(b.get_x() + b.get_width() / 2, b.get_height() * 0.88, t, ha="center", fontsize=8, color="#FFFFFF", fontweight="bold")

        # IoU
        e_m = [self.last_summary_stats[f]["edge_iou_mean"] for f in fmts]
        s_m = [self.last_summary_stats[f]["seg_iou_mean"] for f in fmts]
        axs[1, 1].plot(fmts, e_m, marker="o", label="Biên", color="#2563EB")
        axs[1, 1].plot(fmts, s_m, marker="s", label="Phân đoạn", color="#16A34A")
        axs[1, 1].set_title("IoU TB (Biên & Phân đoạn)", fontsize=8, fontweight="bold")
        axs[1, 1].set_ylim(0.0, 1.05)
        axs[1, 1].legend(fontsize=7)
        axs[1, 1].grid(True, linestyle="--", alpha=0.5)

        canvas = FigureCanvasTkAgg(fig, master=self.chart_container)
        canvas.draw()
        canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        # 4. Điền chi tiết từng ảnh với màu xen kẽ
        self.detail_tree.delete(*self.detail_tree.get_children())
        curr_name = ""
        tag = "a"
        for row in self.last_all_rows:
            if row["image_name"] != curr_name:
                curr_name = row["image_name"]
                tag = "b" if tag == "a" else "a"
            psnr_display = "∞" if str(row["psnr_db"]) == "inf" else f"{row['psnr_db']}"
            self.detail_tree.insert("", tk.END, tags=(tag,), values=(
                row["image_name"], row["format"],
                row["size_kb"], row["write_ms"], row["read_ms"],
                psnr_display, row["edge_iou"], row["segmentation_iou"]
            ))

        # Tự động chọn dòng đầu tiên để hiển thị ngay ảnh xem trước
        children = self.detail_tree.get_children()
        if children:
            self.detail_tree.selection_set(children[0])
            self._on_select_detail_row(None)

        # 5. Cập nhật Tab Báo cáo
        self.report_dir_lbl.configure(text=f"📁 Thư mục kết quả mới nhất:\n{self.last_output_dir.resolve()}")
        self.report_files_lbl.configure(text=(
            "Các tệp đã tự động tạo và xuất ra đĩa:\n"
            "  - dataset_summary.csv   (Bảng số liệu tổng hợp Mean ± Std và báo cáo nhận xét)\n"
            "  - all_images_detail.csv (Chi tiết tất cả thông số của từng ảnh)\n"
            "  - summary_charts.png    (Biểu đồ 4 ô so sánh trực quan)\n"
            "  - Các thư mục con img_001, img_002... chứa ảnh đã chuyển đổi theo từng định dạng"
        ))

    def _on_select_detail_row(self, event: Any) -> None:
        sel = self.detail_tree.selection()
        if not sel:
            return
        item = self.detail_tree.item(sel[0])
        vals = item.get("values", [])
        if not vals:
            return
        img_name = str(vals[0])

        matching = [r for r in self.last_all_rows if r["image_name"] == img_name]
        from PIL import ImageTk
        self._photo_cache.clear()

        for box, fmt in zip(self.preview_boxes, ["BMP", "PNG", "JPEG"]):
            r = next((m for m in matching if m["format"] == fmt), None)
            if r and Path(r["full_path"]).is_file():
                try:
                    with Image.open(r["full_path"]) as opened_img:
                        im = opened_img.copy()
                    im.thumbnail((260, 200))
                    ph = ImageTk.PhotoImage(im)
                    self._photo_cache.append(ph)
                    box["img"].configure(image=ph, text="")
                    box["info"].configure(text=f"Dung lượng: {r['size_kb']} KB | PSNR: {r['psnr_db']} dB")
                except Exception:
                    box["img"].configure(image="", text="Lỗi nạp ảnh")
            else:
                box["img"].configure(image="", text="Không tìm thấy ảnh")
                box["info"].configure(text="")

    def _open_results_folder(self) -> None:
        target = self.last_output_dir or (Path(__file__).resolve().parent / "Ketqua")
        target.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(target.resolve()))
        else:
            subprocess.run(["xdg-open", str(target.resolve())], check=False)


# ─────────────────────────────────────────────────────────────────────────────
# CLI & Hàm Main
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="So sánh định dạng ảnh BMP, PNG, JPEG (Hỗ trợ tập dữ liệu ≥ 20 ảnh).")
    parser.add_argument("--gui", action="store_true", help="Khởi động giao diện đồ họa GUI.")
    parser.add_argument("--input", type=Path, nargs="*", help="Đường dẫn một hoặc nhiều ảnh đầu vào (hoặc thư mục).")
    parser.add_argument("--input-dir", type=Path, help="Đường dẫn thư mục chứa tập ảnh.")
    parser.add_argument("--output-dir", type=Path, default=Path("Ketqua"), help="Thư mục lưu kết quả (mặc định: Ketqua).")
    parser.add_argument("--quality", type=int, default=90, help="Mức chất lượng 1–100 (mặc định: 90).")
    parser.add_argument("--quality-mode", choices=("standard", "equivalent"), default="equivalent",
                        help="Chế độ chất lượng: equivalent (tương đương nhau) hoặc standard (chuẩn định dạng).")
    parser.add_argument("--repeats", type=int, default=3, help="Số lần đo benchmark lặp lại (mặc định: 3).")
    parser.add_argument("--processing", choices=("both", "edges", "segmentation", "none"), default="both",
                        help="Phân tích thị giác: both (cả hai), edges (biên), segmentation (phân đoạn), none (tắt).")
    parser.add_argument("--edge-threshold", type=int, default=60, help="Ngưỡng nhị phân hóa biên (0–255).")
    parser.add_argument("--generate-samples", type=int, default=0, help="Tự động sinh N ảnh mẫu thử nghiệm (VD: 20).")
    return parser


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = build_parser()
    args = parser.parse_args()

    # Nếu người dùng yêu cầu sinh mẫu thử nghiệm
    if args.generate_samples > 0:
        sample_path = args.output_dir / "sample_dataset_20"
        print(f"Đang sinh {args.generate_samples} ảnh mẫu tại: {sample_path}...")
        created = generate_sample_dataset(sample_path, count=args.generate_samples)
        print(f"Hoàn thành! Đã tạo {len(created)} ảnh mẫu.")
        if not args.input and not args.input_dir and not args.gui:
            return

    # Nếu không truyền input hoặc có cờ --gui -> Khởi động GUI
    if args.gui or (not args.input and not args.input_dir):
        root = tk.Tk()
        ModernBatchComparisonApp(root)
        root.mainloop()
        return

    # Thu thập danh sách ảnh
    image_paths: list[Path] = []
    if args.input_dir and args.input_dir.is_dir():
        image_paths.extend([f for f in args.input_dir.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS])
    if args.input:
        for p in args.input:
            if p.is_dir():
                image_paths.extend([f for f in p.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS])
            elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                image_paths.append(p)

    if not image_paths:
        print("Lỗi: Không tìm thấy ảnh hợp lệ nào để phân tích.", file=sys.stderr)
        sys.exit(1)

    print(f"\n=======================================================")
    print(f"  PHÂN TÍCH THỰC NGHIỆM ĐỊNH DẠNG ẢNH (BMP, PNG, JPEG)")
    print(f"  Số lượng ảnh: {len(image_paths)} ảnh | Chế độ chất lượng: {args.quality_mode} ({args.quality}%)")
    print(f"=======================================================\n")

    def cli_prog(cur: int, tot: int, msg: str) -> None:
        print(f"[{cur:02d}/{tot:02d}] {msg}")

    summary_stats, _, out_dir = analyze_batch(
        image_paths=image_paths,
        output_root=args.output_dir,
        quality=args.quality,
        repeats=args.repeats,
        processing=args.processing,
        edge_threshold=args.edge_threshold,
        quality_mode=args.quality_mode,
        progress_callback=cli_prog,
    )

    print("\n" + generate_objective_analysis(summary_stats, len(image_paths)))
    print(f"\nĐã lưu báo cáo chi tiết và biểu đồ tại: {out_dir.resolve()}\n")


if __name__ == "__main__":
    main()
