# mmcad-render

Region-ID raster and multi-view compare for `.glb` models: the engine behind `mmcad compare`.

It is **opt-in**. Default native and WASM builds do not link this crate, and it adds no external dependency.

```sh
cargo build --release -p mmcad-cli --features compare
mmcad compare model.glb --ref ref.glb --views views.json --limits limits.json --overlay out --json
```

Both models are drawn with the same orthographic cameras as maps of named regions (hair, skin, cloth, ...). The report says how far the **outer contour** and the **boundaries between regions** are apart, with the worst place in each view. A silhouette score alone can stay at 99.9 % while a fringe or a collar is far off.

The files may come from any tool. The model under test never changes the frame: centre and scale come from the reference.

## `views.json`

```json
{
  "size": 1024,
  "measure": "height",
  "band": 2,
  "regions": { "hair": ["hair*"], "skin": ["skin", "ear*"] },
  "views": [
    { "name": "front" },
    { "name": "three_quarter", "yaw": 35, "pitch": 4 }
  ]
}
```

| Key | Meaning |
|---|---|
| `size` | Image width and height in pixels, 16 to 4096. Default 1024. |
| `measure` | The length that counts as 100 %: `"height"` of the reference (default), or `{"from": "chin", "to": "crown"}`, the distance between two named nodes of the reference. |
| `band` | Height of a `width_max` band in percent of the measure. Default 2. |
| `frame` | Optional `{"center": [x, y, z], "height": h}` for a close-up, in the length unit of the files with Z up. glTF files, including those mmcad exports, are in metres. The image then shows `h` of height. Without it, the image fits the bounding sphere of the reference. |
| `regions` | Region name to name patterns (`*`, `?`, case-sensitive). The material name decides first, then the mesh name, then the node name. Parts without a match form the region `other` and are listed in `unmapped`. |
| `views[].yaw` | Degrees. 0 looks at the front (camera at -Y), 90 at the right side (camera at +X). The front of a `.glb` is glTF +Z; add 180 for files that face the other way. |
| `views[].pitch` | Degrees. Positive raises the camera. |
| `views[].roll` | Degrees. Positive turns the picture clockwise. |
| `views[].ref`, `views[].morphs` | Reserved for label images and morph weights. Giving them is an error for now. |

Unknown keys and keys given twice are errors. At most 512 views.

## Metrics

Distances and widths are in percent of the measure. Pixel positions are `[x, y]` from the top left.

| Metric in `limits.json` | Meaning |
|---|---|
| `iou:figure`, `iou:REGION` | Intersection over union in percent. |
| `area:figure`, `area:REGION` | Area of the model in percent of the reference. |
| `outline_mean`, `outline_max` | Distance between the outer contours: mean of both directions, and the largest one. Contours of holes count. |
| `inner_mean:A\|B`, `inner_max:A\|B` | The same for the boundary between two regions. |
| `width_max` | Largest difference in figure width, averaged over a band. The width runs from the leftmost to the rightmost pixel, so a gap in between (between two legs, for example) does not show. Only full bands in which both figures fill every row count, so missing ends do not show either. Use it together with `outline_max`, which sees both. |

A part thinner than one pixel can fall between pixel centres and disappear. If that happens on both sides, the metric counts as not visible; raise `size` or use a close-up `frame`.

## `limits.json`

```json
{
  "limits": [
    { "view": "*", "metric": "inner_mean:hair|skin", "max": 1.0 },
    { "view": "front", "metric": "iou:figure", "min": 98 }
  ],
  "waivers": [
    { "view": "side", "metric": "inner_mean:hair|skin", "max": 1.6, "reason": "references disagree; front view has priority" }
  ]
}
```

- A limit needs `max`, `min` or both. `view` is a pattern.
- A waiver replaces one bound with its own and must give a `reason`. Waivers that were not needed are listed in `unused_waivers`.
- A limited metric that only one side shows is listed in `unmeasured` and fails. This includes `iou` and `area` of a region that is gone from the model, although the report shows them as 0.
- If neither side shows it in a view, the view is listed in `not_visible` and does not fail, unless no view could measure that limit.
- A model that reaches outside the image fails with `compare_clipped`. With `frame`, cutting the figure is allowed on every side of the image where the reference is cut as well. What lies completely outside the frame is not checked.
- Without `--limits` the numbers are only reported: apart from `compare_clipped`, the result is `ok` however different the models are.

Exit codes: `0` passed, `1` usage or file error, `2` a limit failed or could not be measured.

## Overlay colours

Grey: same region. Blue: only the reference. Orange: only the model. Magenta: both, but different regions.

## Limits of the reader

- Skinned meshes are placed by their joints at the pose stored in the file; animations are not played.
- Morph targets are read as weight 0. A file with non-zero default weights is refused.
- Surfaces are drawn opaque and two-sided; textures and transparency are ignored.
- Per file, after expanding shared meshes: 2 million triangles, 4 million vertices, 100,000 parts, 500,000 joints, 4 joint sets per vertex. The file may have 256 MiB, of which 32 MiB JSON.
- One run may take 8 billion pixel visits, enough for about 100 views of a 250,000-triangle model at 1024 px.
- Sparse accessors, external buffers and compressed meshes are refused.

## Tests

```sh
cargo test --release -p mmcad-render
cargo test --release -p mmcad-cli --features compare --test compare_cli
node tests/compare_wasm.mjs   # Native == WASM; the build commands are at the top of the file
```
