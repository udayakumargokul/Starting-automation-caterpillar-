#!/usr/bin/env python3
"""
Generate print-ready OpenCV ArUco markers (PNG + 4-page A4 vector PDF) for Team ORION Tankbot.

Reads dictionary, IDs, roles, and default physical size directly from
`tankbot_start_zone/config/markers.yaml`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import cairo
import cv2
import numpy as np
from PIL import Image
import yaml

MM_TO_PT = 72.0 / 25.4
A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0
# 12 px/mm = 304.8 DPI: exact integer pixels per mm (200 mm -> 2400 px, divisible by 6 cells)
PX_PER_MM = 12
DPI_EXACT = PX_PER_MM * 25.4  # 304.8 DPI

DIRECTION_META = {
    0: ('North', 'NORTH — ID 0', 'ID_0_North.png'),
    1: ('West', 'WEST — ID 1', 'ID_1_West.png'),
    2: ('East', 'EAST — ID 2', 'ID_2_East.png'),
    3: ('South', 'SOUTH — ID 3', 'ID_3_South.png'),
}


def load_markers_yaml(yaml_path: Path) -> dict[str, Any]:
    with yaml_path.open('r', encoding='utf-8') as f:
        raw = yaml.safe_load(f) or {}
    params = raw.get('/**', raw).get('ros__parameters', raw)
    return params.get('markers', params)


def generate_aruco_grid(dictionary_name: str, marker_id: int) -> np.ndarray:
    """Return exact binary 2D grid (0=black, 255=white) including black border."""
    if not hasattr(cv2.aruco, dictionary_name):
        raise ValueError(f'Unknown OpenCV ArUco dictionary: {dictionary_name}')
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    grid_cells = int(dictionary.markerSize) + 2  # inner bits + 1-cell black border on each side
    if hasattr(cv2.aruco, 'generateImageMarker'):
        grid = cv2.aruco.generateImageMarker(dictionary, marker_id, grid_cells, borderBits=1)
    else:
        grid = cv2.aruco.drawMarker(dictionary, marker_id, grid_cells, borderBits=1)
    # Enforce strict binary 0 / 255
    return np.where(grid > 127, np.uint8(255), np.uint8(0))


def render_a4_png(
    grid: np.ndarray,
    marker_id: int,
    label: str,
    role: str,
    dictionary_name: str,
    marker_size_mm: float,
    out_path: Path,
) -> None:
    """Render an A4 portrait PNG at exact 12 px/mm (304.8 DPI) with sharp black/white cells."""
    w_px = int(round(A4_WIDTH_MM * PX_PER_MM))    # 2520 px
    h_px = int(round(A4_HEIGHT_MM * PX_PER_MM))   # 3564 px

    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, w_px, h_px)
    ctx = cairo.Context(surface)
    # Scale Cairo coordinates directly to millimeters!
    ctx.scale(PX_PER_MM, PX_PER_MM)
    ctx.set_antialias(cairo.ANTIALIAS_NONE)
    _draw_a4_marker_page(ctx, grid, marker_id, label, role, dictionary_name, marker_size_mm)

    buf = surface.get_data()
    arr = np.frombuffer(buf, dtype=np.uint8).reshape((h_px, w_px, 4))
    # Cairo RGB24 on little-endian is BGRX
    rgb = arr[:, :, [2, 1, 0]].copy()
    img = Image.fromarray(rgb, mode='RGB')
    img.save(out_path, format='PNG', dpi=(DPI_EXACT, DPI_EXACT))


def _draw_a4_marker_page(
    ctx: cairo.Context,
    grid: np.ndarray,
    marker_id: int,
    label: str,
    role: str,
    dictionary_name: str,
    marker_size_mm: float,
) -> None:
    """Draw one A4 page in millimeter coordinates."""
    # Pure white background
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.rectangle(0.0, 0.0, A4_WIDTH_MM, A4_HEIGHT_MM)
    ctx.fill()

    if marker_size_mm > A4_WIDTH_MM - 2.0:
        raise ValueError(f'Marker size {marker_size_mm} mm exceeds A4 width ({A4_WIDTH_MM} mm)')

    marker_x = 0.5 * (A4_WIDTH_MM - marker_size_mm)
    marker_y = 48.5 if marker_size_mm <= 205.0 else 0.5 * (A4_HEIGHT_MM - marker_size_mm)

    # Label block strictly outside top quiet zone (y <= 24 mm; quiet zone is 24..48.5 mm)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)
    ctx.set_source_rgb(0.0, 0.0, 0.0)
    ctx.select_font_face('Sans', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(10.0)
    _draw_centered_text(ctx, label, A4_WIDTH_MM * 0.5, 16.5)

    ctx.select_font_face('Sans', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(3.5)
    _draw_centered_text(
        ctx,
        f'Dictionary: {dictionary_name}   |   Marker ID: {marker_id} ({role})   |   '
        f'Black Border Size: {marker_size_mm:.1f} × {marker_size_mm:.1f} mm',
        A4_WIDTH_MM * 0.5,
        23.5,
    )

    # Marker cells (sharp edges, pure black & white, zero decoration inside quiet zone)
    ctx.save()
    ctx.set_antialias(cairo.ANTIALIAS_NONE)
    n_cells = grid.shape[0]
    cell_mm = marker_size_mm / float(n_cells)
    # Paint solid black outer square first, then white interior cells so cell seams never show subpixel hairlines
    ctx.set_source_rgb(0.0, 0.0, 0.0)
    ctx.rectangle(marker_x, marker_y, marker_size_mm, marker_size_mm)
    ctx.fill()

    ctx.set_source_rgb(1.0, 1.0, 1.0)
    for r in range(n_cells):
        for c in range(n_cells):
            if grid[r, c] > 127:
                ctx.rectangle(
                    marker_x + c * cell_mm,
                    marker_y + r * cell_mm,
                    cell_mm,
                    cell_mm,
                )
                ctx.fill()
    ctx.restore()


def _draw_centered_text(ctx: cairo.Context, text: str, cx: float, y: float) -> None:
    ext = ctx.text_extents(text)
    ctx.move_to(cx - (ext.width * 0.5 + ext.x_bearing), y)
    ctx.show_text(text)


def verify_marker_image(
    img_bgr: np.ndarray,
    expected_id: int,
    dictionary_name: str,
) -> tuple[bool, str]:
    """Run OpenCV ArUco detection on an image and verify exact single-ID detection."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return (False, f'No marker detected (expected ID {expected_id})')
    detected_ids = [int(x) for x in ids.flatten()]
    if detected_ids != [expected_id]:
        return (False, f'Detected IDs {detected_ids} != expected [{expected_id}]')
    c = corners[0].reshape(4, 2)
    width_px = float(np.linalg.norm(c[1] - c[0]))
    height_px = float(np.linalg.norm(c[3] - c[0]))
    return (True, f'Detected ID {expected_id} cleanly (box={width_px:.1f}x{height_px:.1f} px)')


def main() -> int:
    default_yaml = Path(__file__).resolve().parents[1] / 'src' / 'tankbot_start_zone' / 'config' / 'markers.yaml'
    parser = argparse.ArgumentParser(description='Generate print-ready OpenCV ArUco markers for Tankbot.')
    parser.add_argument('--markers-yaml', type=Path, default=default_yaml)
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--size-mm', type=float, default=None, help='Override marker size in mm (default from markers.yaml)')
    args = parser.parse_args()

    cfg = load_markers_yaml(args.markers_yaml)
    dict_name = str(cfg.get('dictionary', 'DICT_4X4_50'))
    known_ids = [int(x) for x in cfg.get('known_ids', [0, 1, 2, 3])]
    roles_cfg = cfg.get('roles', {})
    default_size_mm = float(cfg.get('default_size_m', 0.20)) * 1000.0
    size_overrides = cfg.get('size_overrides_m', {})

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / 'Tankbot_ArUco_Markers_A4.pdf'

    pdf_surface = cairo.PDFSurface(
        str(pdf_path), A4_WIDTH_MM * MM_TO_PT, A4_HEIGHT_MM * MM_TO_PT
    )
    pdf_ctx = cairo.Context(pdf_surface)

    generated_pngs: list[tuple[int, Path, float]] = []

    for mid in known_ids:
        direction, default_label, default_fname = DIRECTION_META.get(
            mid, (f'ID{mid}', f'MARKER — ID {mid}', f'ID_{mid}.png')
        )
        role = str(roles_cfg.get(f'id_{mid}', direction.lower()))
        if args.size_mm is not None:
            size_mm = float(args.size_mm)
        elif f'id_{mid}' in size_overrides:
            size_mm = float(size_overrides[f'id_{mid}']) * 1000.0
        else:
            size_mm = default_size_mm

        grid = generate_aruco_grid(dict_name, mid)
        png_path = out_dir / default_fname
        render_a4_png(grid, mid, default_label, role, dict_name, size_mm, png_path)
        generated_pngs.append((mid, png_path, size_mm))

        pdf_ctx.save()
        pdf_ctx.scale(MM_TO_PT, MM_TO_PT)
        _draw_a4_marker_page(pdf_ctx, grid, mid, default_label, role, dict_name, size_mm)
        pdf_ctx.restore()
        pdf_ctx.show_page()

    pdf_surface.finish()

    # Verify every generated PNG with OpenCV
    all_ok = True
    for mid, png_path, size_mm in generated_pngs:
        img = cv2.imread(str(png_path))
        ok, msg = verify_marker_image(img, mid, dict_name)
        print(f'[VERIFY PNG] {png_path.name} ({size_mm:.1f} mm, {dict_name}): {ok} — {msg}')
        all_ok = all_ok and ok

    print(f'Generated PDF: {pdf_path}')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
