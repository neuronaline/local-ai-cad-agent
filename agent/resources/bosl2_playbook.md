# BOSL2 Quick Reference

## 1. Includes, Reserved Constants & `$slop`

```scad
include <BOSL2/std.scad>        // Always first; NEVER use `use <BOSL2/...>`
// Optional sub-libraries (after std.scad):
// threading.scad, screws.scad, gears.scad, joiners.scad, bottlecaps.scad,
// walls.scad, hinges.scad, nema_steppers.scad, linear_bearings.scad

$fn = 48;     // <= 36 for threading.scad / bottlecaps.scad
$slop = 0.12; // Clearance parameter (see below)
EPS = 0.01;
```

- **Never use `use <BOSL2/...>`:** it strips global constants (`TOP`, `BOTTOM`, `CENTER`) and breaks BOSL2.
- **Never reassign reserved BOSL2 constants at top level:** `TOP`, `BOTTOM`, `BOT`, `UP`, `DOWN`, `LEFT`, `RIGHT`, `FRONT`, `FWD`, `FORWARD`, `BACK`, `CENTER`, `CTR`, `CENTRE`, `INCH`, `EPSILON`, `INF`, `NAN`, `PHI`, `IDENT`, `SEGMENT`, `RAY`, `LINE`, `EDGES_ALL`, `EDGES_NONE`, `CORNERS_ALL`, `CORNERS_NONE`, `EDGE_OFFSETS`, `CORNER_OFFSETS`, `EMPTY_VNF`, `BOSL_VERSION`, `BOSL2_SHAPES2D`. Use descriptive names (`TOP_THICK`, `EPS = 0.01`).
- **`$slop` scaling:** `threading.scad` and threaded `screw_hole(..., thread = true)` add `4 * $slop` diametral (`2 * $slop` radial); unthreaded `screw_hole()` uses ISO/ASME `tolerance` (`"close"|"normal"|"loose"`); `nut_trap_side()`/`nut_trap_inline()` and `joiners.scad` add `2 * $slop` total width; `generic_bottle_cap()` uses radial `tolerance = 0.2` (not `$slop`). Typical starting values: PLA `0.10–0.12`, PETG `0.13–0.17`, ABS/ASA `0.12–0.15`, TPU `0.08–0.10`.
- **No 3D minkowski wrappers:** `offset3d()`, `round3d()`, `minkowski_difference()` are blocked (they freeze CGAL).

## 2. Common Modules

- **Core (`std.scad`):** `cuboid()`, `cyl()`, `prismoid()`, `rect_tube()`, `tube()`, `teardrop()`, `round_corners()` + `offset_sweep()`.
- **Mechanical:** `threaded_rod()`, `threaded_nut()`, `trapezoidal_threaded_rod()` (`threading.scad`); `screw_hole()`, `nut_trap_side()`, `nut_trap_inline()` (`screws.scad`); `spur_gear()`, `ring_gear()`, `rack()`, `gear_dist()` (`gears.scad`); `dovetail()`, `snap_pin()` (`joiners.scad`); `knuckle_hinge()` (`hinges.scad`); `generic_bottle_neck()`, `generic_bottle_cap()`, `pco1881_neck()`, `pco1881_cap()` (`bottlecaps.scad`).

## 3. Grounding & Attachment Traps

- **Default anchor:** `cuboid`, `cyl`, `tube`, and `teardrop` default to `anchor = CENTER` (`prismoid` and `rect_tube` default to `BOTTOM`). Pass `anchor = BOTTOM` to rest on `Z = 0`.
- **Bottom-edge rounding:** On flat-base FDM parts, prefer `chamfer1`, `rounding = R, teardrop = true`, or `rounding = R, except = BOTTOM` to avoid steep bottom curls.
- **Trap 1 — Child origin is parent `CENTER`:** Even with `anchor = BOTTOM`, children inside `{ ... }` start at parent `CENTER` (`Z = H/2`), not `Z = 0`. Reference a face first: `position(BOTTOM) up(z) ...`, `position(TOP) up(EPS) ...`, or `align(TOP, inside = true, shiftout = EPS) ...`.
- **Trap 2 — `diff()` overshoot & cavity rounding:** In `diff()`, BOSL2 overlap defaults to `0`. Add `shiftout = EPS` (or `up(EPS)`) on subtracted pockets flush with `TOP`, and pass `except = TOP` when rounding an open-top subtracted cavity so it does not leave an inward rim lip:

```scad
diff()
cuboid([W, L, H], rounding = R, teardrop = true, except = TOP, anchor = BOTTOM) {
    align(TOP, inside = true, shiftout = EPS)
        tag("remove") cuboid([W - 2*T, L - 2*T, H - T + EPS], rounding = max(0.5, R - T), except = TOP);
}
```

## 4. Sub-Library Gotchas

- **`teardrop(d = D, l = L, ang = 45)`:** `d` and `l` are keyword-only (positional order is `(h, r)`). Extrudes along **Y** with apex pointing **`+Z`**. For an **X-axis** bore, use `zrot(90) teardrop(...)` (never `xrot(90)`). Note: `ycyl(..., teardrop = true)` without `rounding` is just a plain cylinder.
- **`threading.scad`:** Keep `$fn <= 36`. Minor root diameter is `d_minor ≈ d - 1.0825 * pitch` for ISO `threaded_rod()` (or `d - 2 * thread_depth`, default `d - pitch`, for `trapezoidal_threaded_rod()`) — size internal bores `<= d_minor - 2 * wall`. Pass `internal = true` for female cutouts. For `trapezoidal_threaded_rod()`, pass `thread_angle = 90` with `thread_depth <= 0.4 * pitch` (e.g. `0.35 * pitch`) for 45° printable flanks with flat crests.
- **`bottlecaps.scad`:** Caps (`generic_bottle_cap()`, `pco1881_cap()`) already default to `anchor = BOTTOM, orient = UP` with their flat outer top resting on `Z = 0` (do not flip with `orient = DOWN`). Avoid `sp_cap()` and `mason_cap()` at any `$fn` (upstream bug detaches thread helix).
- **`gears.scad`:** In `rack(mod = M, ...)`, `mod =` is keyword-only and teeth already face `+Z` (do not `xrot(90)`).
- **`hinges.scad`:** Keep default `fill = true` on `knuckle_hinge()` (do not set `fill = false` when `arm_height = 0`) so knuckles join cleanly to the wall.
