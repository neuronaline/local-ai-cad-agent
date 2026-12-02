# OpenSCAD Quick Reference

## 1. Syntax & Scope Traps

```scad
$fn = 48;     // Typical curve resolution (<= 36 for helical threads)
EPS = 0.01;   // Boolean cutter/union overlap clearance
```

| Feature | OpenSCAD (Valid) | Common Pitfall |
|---|---|---|
| Comments | `//` or `/* */` | `#` is a debug highlight modifier, not a comment |
| Booleans / Null | `true`, `false`, `undef` | `True`, `False`, `None` |
| Exponent | `b ^ e` or `pow(b, e)` | `b ** e` |
| Trigonometry | `sin(deg)`, `cos(deg)`, `atan2(y, x)` (**degrees**) | Multiplying by `PI / 180` |
| Branching | `if (...) {} else if (...) {}` | `elif` |
| Scope | Variables are immutable per scope — use `cond ? a : b` or `let()` | Reassigning outer vars inside `if {}`/`for {}` |
| Modifiers | Remove `!` (root), `*` (disable), and `%` (background) from final geometry | Leaves partial/empty STL export |

## 2. Primitives & Centering

| Primitive | `center = true` | Default (`center = false`) |
|---|---|---|
| `cube([x, y, z])` | Centered on X, Y, Z | `(0, 0, 0)` to `(x, y, z)` |
| `cylinder(h, r\|d, r1, r2, d1, d2)` | Centered on Z only; X/Y at `(0, 0)` | Base at `Z = 0` (`0..h`); X/Y at `(0, 0)` |
| `sphere(r\|d)` | Always centered at `(0, 0, 0)` | Always centered at `(0, 0, 0)` |
| `square([x, y])` (2D) | Centered on X, Y | `(0, 0)` to `(x, y)` |
| `circle(r\|d)` (2D) | Always centered at `(0, 0)` | Always centered at `(0, 0)` |

## 3. Extrusions & Manifold CSG

- `linear_extrude()` and `rotate_extrude()` accept **2D children only** (`square`, `circle`, `polygon`, `text`, `offset`). Apply 3D `rotate`/`translate` outside the extrusion.
- In `rotate_extrude()`, keep all 2D profile points on one side of X (`X >= 0`); crossing `X = 0` fails compilation.
- In `polyhedron(points, faces)`, exterior faces must wind clockwise when viewed from outside (flipped winding produces inverted/non-manifold meshes).
- Avoid 3D `minkowski()` (slow/hangs on complex shapes); prefer 2D `offset()` or `hull()`.
- Transform order evaluates right-to-left: `translate([x, y, z]) rotate([ax, ay, az]) shape();`.
- **Manifold overlap (`EPS`):**
  - Overshoot `difference()` cutters by `EPS` on both sides to prevent coplanar faces.
  - Overlap adjoining solids in `union()` by `EPS` (avoid flush zero-overlap contact).
  - Wrap multiple base solids in an explicit `union()` as the first child of `difference()`.
- **Self-checks:** Use `assert(cond, "msg");` and `echo(key=val);` to guard critical bores, clearances, and wall thicknesses; both surface directly in `cad_build` output.

## 4. Minimal Helpers (Pure OpenSCAD)

```scad
// Rounded box resting on Z = 0
module rounded_box(w, l, h, r) {
    hull()
        for (x = [-w/2 + r, w/2 - r], y = [-l/2 + r, l/2 - r])
            translate([x, y, 0]) cylinder(h = h, r = r);
}

// Self-supporting horizontal teardrop bore (apex along +Y; rotate([90, 0, 0]) for Y-axis or rotate([90, 0, 90]) for X-axis so apex points +Z — never -90)
module teardrop_hole(d, h) {
    r = d / 2;
    linear_extrude(height = h, center = true, convexity = 4)
        hull() {
            circle(r = r);
            polygon([[-r * sin(45), r * cos(45)], [0, r * sqrt(2)], [r * sin(45), r * cos(45)]]);
        }
}

// Multi-part plate layout
PART_TYPE = "ALL"; // [ALL, A, B]
PART_GAP = 10.0;   // mm
```
