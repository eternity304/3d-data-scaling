# Gallery | A controlled multi-view test scene

26 December 2026 · [Renderer](../omega_pilot/gallery.py) · [Preview measurements](gallery-geometry.json) · [Geometry tests](../tests/test_gallery.py)

The [paired attribution validation](specificity-results.md) found a larger average scene effect on wide views for several methods. In that generator, changing baseline also changed camera yaw. This gallery separates those camera controls and adds occlusion and appearance controls. The room contains a foreground slatted screen, a rotated block, a sphere on a pedestal, a pendant, a bench, a tiled floor, a patterned print and repeated wall slats. The original geometry and procedural materials require no downloaded assets.

![Preview seed 41000. The same anchor and three calibrated views appear above separate travel, yaw, occluder and depth controls.](gallery-preview.png)

## Split and conditions

Seed 41000 is the **preview** for rendering and calibration checks. Seeds 41100–41107 are **held out**. Each varies object placement and orientation, with possible horizontal reflection. All 16 conditions of a layout stay together. Treat eight layouts as eight paired units within one scene family. Shared room structure limits transfer claims. These are synthetic images with simple diffuse shading.

| Factor | Levels | Held fixed in a paired comparison |
| --- | --- | --- |
| Travel scale | 0.10 m, 0.65 m | All rotations |
| Turn scale | 0.10 m, 0.65 m at 4.8 m reference distance | All camera centres |
| Screen | Off, on | Rest of scene and cameras |
| Recolor | Original, alternate palette | Depth, instance IDs and cameras |

For signed steps 0, −1, 0.55 and 1.25, camera x equals step times travel. Camera yaw is −atan(step × turn scale / 4.8). Turn scale parameterizes the yaw sequence in metres, not radians. For each screen and color setting the motion conditions share an identical anchor. Switching travel may still change field overlap, occlusions and visible objects. The screen introduces texture as well as occlusion.

## Outputs and checks

The four 416 × 416 frames have RGB in [0, 1] (float32 NCHW), depth along the optical axis in metres, 3 × 4 camera-from-world poses, a shared 3 × 3 intrinsic matrix and per-pixel integer instance IDs. OpenCV axes, pixel centres at half integers, principal point (208, 208), focal length 399.36 pixels. Object names, condition, seed, overlap and SHA-256 accompany each export. All rays hit a surface. The renderer uses analytic ray intersections and world-space materials.

The [96-pixel preview diagnostic](gallery-geometry.json) backprojects anchor points, checks projected object and depth, then measures the median angle between viewing rays for each support and averages across supports. With screen present and large turn, short and long travel yielded about 1.04° and 6.35°. This validates a geometric difference. Resolution affects visibility estimates near edges and slanted surfaces. At 416 pixels on condition 14, depth-only overlap was 84.03% and the stricter instance-and-depth check gave 83.86%. Tests check known primitive intersections, floor height, fixed rotations and centres, depth invariance to recoloring, occluded pixel IDs, and sensitivity to a deliberately reversed translation.

## How to use the held-out layouts

Keep every test frame, target and gradient out of training, method choice, attribution scoring and hyperparameter tuning. Use separate development queries to define a selection policy. Before evaluating a frozen policy, specify its training data budget, simple geometry and activation controls, optimizer, seeds and the decision threshold. The primary geometric endpoint is relative rotation error in degrees, averaged across supports, equally weighted conditions and then layouts. Report matched changes by travel at fixed yaw, by yaw at fixed travel and by screen and palette conditions. For a frozen policy comparison pair by layout and training order. Record intact and adapted error as well as raw loss. No inference about depth improvement from a rotation-only update. No model has been evaluated on this test split.

## Reproduce the preview

Use the pilot Python environment. Export creates a new directory and refuses to overwrite a previous sample. Condition indices follow the table in nested order with recoloring changing fastest. Condition 14 is long travel, large turn, screen present, original colors.

```bash
source scripts/cluster-env.sh
module load python/3.11.5 cuda/12.9
source "$GEOMETRY_ROOT/venv/bin/activate"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m omega_pilot.gallery_export "$GEOMETRY_ROOT/runs/gallery-preview-41000" --condition 14
python3 -B -m omega_pilot.gallery_checks
python3 -B -m omega_pilot.gallery_export /tmp/gallery-preview.png --plate-fonts /usr/share/fonts/truetype/dejavu
```

The PNG uses the preview fixture only. The full-resolution preview archive is private to scratch. Rendering the full held-out grid is deferred until a policy is frozen.
