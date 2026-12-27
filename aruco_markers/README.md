# Printable ArUco Markers — Team ORION Tankbot

Generated directly from [markers.yaml](file:///home/gokul/.gemini/antigravity/scratch/tankbot_ws/src/tankbot_start_zone/config/markers.yaml) using OpenCV's deterministic `cv2.aruco` dictionary (`DICT_4X4_50`) and Cairo vector PDF geometry.

## Marker Inventory

| ID | Direction | Label | File | Size (Black Border) |
|---|---|---|---|---|
| `0` | North | `NORTH — ID 0` | `ID_0_North.png` | `200.0 × 200.0 mm` |
| `1` | West | `WEST — ID 1` | `ID_1_West.png` | `200.0 × 200.0 mm` |
| `2` | East | `EAST — ID 2` | `ID_2_East.png` | `200.0 × 200.0 mm` |
| `3` | South | `SOUTH — ID 3` | `ID_3_South.png` | `200.0 × 200.0 mm` |

Combined 4-page print-ready PDF: `Tankbot_ArUco_Markers_A4.pdf` (A4 portrait, `210 × 297 mm`).

---

## Regenerating or Changing Physical Marker Size

The physical size is configurable via `--size-mm` or by updating `default_size_m` / `size_overrides_m` in `src/tankbot_start_zone/config/markers.yaml`:

```bash
python3 generate_markers.py
# Or override physical size (e.g. 160 mm for wider side quiet zone on A4):
python3 generate_markers.py --size-mm 160
```

---

## Exact Printing & Mounting Instructions

1. **Paper & Orientation:** Load standard **A4** matte white paper (`210 × 297 mm`), **Portrait** orientation. Use matte/non-glare cardstock or matte lamination to prevent specular glare under arena lighting.
2. **Scale Setting (Critical):** In your PDF viewer or printer dialog, select **100% / Actual Size**. **Never** use "Fit to Page", "Shrink to Printable Area", or "Scale to Fit", which alters the marker dimensions and corrupts `solvePnP` 3D range estimates.
3. **Side Margin Note for 200 mm on A4:** A `200 mm` marker centered on `210 mm` A4 paper leaves `5.0 mm` left and right white margins. If your printer enforces an unprintable edge margin larger than `5 mm`, either enable borderless A4 printing or regenerate at e.g. `180 mm` (`--size-mm 180`) and update `default_size_m: 0.18` in `markers.yaml` to match!
4. **Ruler Verification Before Use:**
   - Measure the printed **outer black square border** of the marker (`200.0 × 200.0 mm`) with a physical ruler. If your measured value differs, update `default_size_m` in `markers.yaml` to the exact measured meter value (e.g. `0.198`).
5. **Backing & Quiet Zone:** Mount each sheet flat onto a rigid, non-warping **white** backing board (at least `20–30 mm` white border around the paper edges improves detection reliability in clutter). Do not place tape, bolts, or stickers across the black square or adjacent white quiet zone.
6. **Competition Rulebook Mounting Limits:** Mount all markers `<= 0.60 m` above the sand surface, outside the obstacle and berm construction zones, and not on arena walls (except up to 1 permitted on a starting-zone attached wall), subject to judge inspection.
