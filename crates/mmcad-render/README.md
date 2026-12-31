# mmcad-render

Region-ID raster and multi-view compare for `.glb` models: the engine behind `mmcad compare`.

It is **opt-in**. Default native and WASM builds do not link this crate, and it adds no external dependency.

```sh
cargo build --release -p mmcad-cli --features compare
mmcad compare model.glb --ref ref.glb --views views.json --limits limits.json --overlay out --json
```

Both models are drawn with the same orthographic cameras as maps of named regions (hair, skin, cloth, ...). The report says how far the **outer contour** and the **boundaries between regions** are apart, with the worst place in each view. A silhouette score alone can stay at 99.9 % while a fringe or a collar is far off.

The files may come from any tool. The model under test never changes the frame: centre and scale come from the reference.

The reference can also be a [picture](#pictures-as-reference). Models that change with the view angle are [posed per view](#shapes-that-depend-on-the-view), and a [sweep](#sweep) finds the angles at which something jumps.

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
| `measure` | The length that counts as 100 %: `"height"` of the reference (default), `{"from": "chin", "to": "crown"}`, the distance between two named nodes of the reference, or a number in the length unit of the files. |
| `band` | Height of a `width_max` band in percent of the measure. Default 2. |
| `frame` | Optional `{"center": [x, y, z], "height": h}` for a close-up, in the length unit of the files with Z up. glTF files, including those mmcad exports, are in metres. The image then shows `h` of height. Without it, the image fits the bounding sphere of the reference. |
| `regions` | Region name to name patterns (`*`, `?`, case-sensitive). The material name decides first, then the mesh name, then the node name. Parts without a match form the region `other` and are listed in `unmapped`. |
| `views[].yaw` | Degrees. 0 looks at the front (camera at -Y), 90 at the right side (camera at +X). The front of a `.glb` is glTF +Z; add 180 for files that face the other way. |
| `views[].pitch` | Degrees. Positive raises the camera. |
| `views[].roll` | Degrees. Positive turns the picture clockwise. |
| `views[].camera` | Optional `{"scale": s, "origin": [x, y, z], "at": [px, py]}`: `s` pixels per length unit, and the point `origin` (default 0, 0, 0) is seen at the pixel position `at` (default: the middle of the image). It takes the place of `frame` in this view. Cameras are orthographic. |
| `views[].clip` | Optional `[left, top, right, bottom]` in pixels: compare only this part of the image. Its border is not a contour. |
| `views[].ref`, `colors` | See [Pictures as reference](#pictures-as-reference). |
| `views[].morphs`, `morphs`, `hidden` | See [Shapes that depend on the view](#shapes-that-depend-on-the-view). |
| `sweep` | See [Sweep](#sweep). |

Unknown keys and keys given twice are errors. At most 512 views.

## Pictures as reference

A drawing can take the place of the reference model: one label picture per view, in which every pixel has the exact colour of its region.

```json
{
  "size": 1024,
  "measure": 0.5,
  "regions": { "hair": ["hair*"], "skin": ["skin", "ear*"] },
  "colors": { "empty": ["#ffffff"], "hair": ["#553322"], "skin": ["#ffccaa", "#dd9977"], "other": ["#808080"] },
  "views": [
    { "name": "front", "ref": "front.png", "camera": { "scale": 1200, "origin": [0, 0, 1.6], "at": [500, 480] }, "clip": [0, 0, 1024, 900] }
  ]
}
```

- `ref` is a path relative to the views file. If every view has one, `--ref` is not needed, and `measure` must be a number.
- `colors` lists the colours of each region, of the background (`empty`) and, if needed, of everything else (`other`). Fully transparent pixels are empty. A colour that is not listed is an error that names the first such pixel, so smoothed edges never count as a region by accident.
- PNG files with a palette, grey or RGB pixels, with or without alpha, up to 8 bits per channel and not interlaced. Width and height must equal `size`.
- A picture says nothing about what lies outside of it. If the drawing touches a border of the image, the model may cross that border.
- `--labels DIR` writes the model itself in these colours, one PNG per view and never clipped. Use it to look at the regions, to make a reference from a model, or to feed your own measuring tools without rendering.

## Shapes that depend on the view

Some models switch or bend parts with the view angle, for example a nose line that shows only from the side.

```json
{
  "morphs": [{ "name": "turn_left", "at": [[0, 0], [30, 1], [90, 0], [360, 0]] }],
  "hidden": [{ "parts": ["nose_line*"], "from": -20, "to": 20 }],
  "views": [{ "name": "front" }, { "name": "side", "yaw": 90, "morphs": { "turn_left": 0.2 } }]
}
```

- `morphs[]` gives a morph target (shape key) its weight as a list of `[yaw, weight]`, with yaw from 0 to 360 in rising order. Between the points the weight is linear, and the list closes over the full circle. Two points at the same yaw make a step; the second one holds from there on.
- `views[].morphs` sets weights for one view and goes before the table. Morphs that are not named keep the weight stored in the file.
- Names come from `extras.targetNames` of the mesh; without them a target is called `"0"`, `"1"`, ... The weight applies to every mesh with a target of that name.
- `hidden[]` leaves out parts by node or mesh name from yaw `from` up to, but not including, `to`. The range may run through 0. Without a range the parts are never drawn.
- Both apply to the model and to a reference `.glb`. A name that no file has is an error.

## Sweep

```json
{ "sweep": { "from": 0, "to": 360, "step": 1 }, "morphs": [], "hidden": [] }
```

A sweep turns the model alone and lists the steps at which the picture changes suddenly: a part that switches on, or a morph that jumps. It needs no reference, and `views` may be left out.

Each step is compared with the one before, in a grid of 32 x 32 cells and by material. Turning moves every edge a little, so a cell normally changes about as much as in the three steps before and after. It is a jump if it changes more than three times their median plus `min`.

| Key | Meaning |
|---|---|
| `from`, `to`, `step` | Degrees of yaw, 4 to 3600 whole steps. Default 0, 360, 1. |
| `pitch` | Default 0. |
| `size` | Image size in pixels. Default 512. |
| `min` | Smallest change that counts, in percent of a cell. Default 25 per degree of `step`, within 10 to 60: that is how far turning alone can move an edge of a model that fills the image. Lower it to look for smaller changes; thin faces seen edge-on then show up too. |

`sweep.jumps` in the report gives for each jump `from`, `to`, the middle of the worst cell `px`, how much of it `changed` and what is `usual` there (percent), the number of `cells`, and the most frequent changes as `materials` `[before, after]`. Only changes of shape, visibility and material are seen, not of textures or vertex colours.

## Metrics

Distances and widths are in percent of the measure. Pixel positions are `[x, y]` from the top left.

| Metric in `limits.json` | Meaning |
|---|---|
| `iou:figure`, `iou:REGION` | Intersection over union in percent. |
| `area:figure`, `area:REGION` | Area of the model in percent of the reference. |
| `left:REGION`, `right:REGION`, `top:REGION`, `bottom:REGION` | How far the left, right, upper or lower end of the region has moved. The report has them with a sign under `moved`: positive is right or down. The outermost 1 % of the pixels on each side is left out. |
| `outline_mean`, `outline_max` | Distance between the outer contours: mean of both directions, and the largest one. Contours of holes count. |
| `inner_mean:A\|B`, `inner_max:A\|B` | The same for the boundary between two regions. |
| `width_max` | Largest difference in figure width, averaged over a band. The width runs from the leftmost to the rightmost pixel, so a gap in between (between two legs, for example) does not show. Only full bands in which both figures fill every row count, so missing ends do not show either. Use it together with `outline_max`, which sees both. |

`REGION` can also be `other`.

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
- `min_px` in a limit leaves out views in which the region, or the boundary, has fewer pixels than this on both sides: `{ "view": "*", "metric": "iou:ear", "min": 80, "min_px": 200 }`. Use it for many angles at once, where a region may show as a sliver in one of them; a waiver cannot excuse a region that is gone. Such views are listed in `not_visible`, and a region that is gone from the model still fails wherever the reference shows more of it.
- `"max_jumps": n` next to `limits` fails the run if the sweep finds more than `n` jumps.
- A limited metric that only one side shows is listed in `unmeasured` and fails. This includes `iou` and `area` of a region that is gone from the model, although the report shows them as 0.
- If neither side shows it in a view, the view is listed in `not_visible` and does not fail, unless no view could measure that limit.
- A model that reaches outside the image fails with `compare_clipped`. With `frame` or `camera`, cutting the figure is allowed on every side of the image where the reference is cut as well. A model that ends exactly at the border has not left the image. What lies completely outside the frame is not checked.
- Without `--limits` the numbers are only reported: apart from `compare_clipped`, the result is `ok` however different the models are.

Exit codes: `0` passed, `1` usage or file error, `2` a limit failed or could not be measured.

## Overlay colours

Grey: same region. Blue: only the reference. Orange: only the model. Magenta: both, but different regions.

## Limits of the reader

- Skinned meshes are placed by their joints at the pose stored in the file; animations are not played.
- Surfaces are drawn opaque and two-sided; textures and transparency are ignored.
- Per file, after expanding shared meshes: 2 million triangles, 4 million vertices, 100,000 parts, 16 million morph target vertices, 500,000 joints, 4 joint sets per vertex. The file may have 256 MiB, of which 32 MiB JSON.
- One run may take 40 billion pixel visits. Placing the models (vertices, morph targets, name patterns of `hidden`) counts as well. The sum is worked out before anything is drawn, so a run that is too large fails early. It is enough for more than 500 views of a 250,000-triangle model and its reference at 1024 px, or for a sweep of 360 steps at 2048 px. A separate limit of the same size holds for boundaries between regions; 60 pairs of touching regions in 360 views stay below it.
- Sparse vertex and joint indices, external buffers and compressed meshes are refused.

## Tests

```sh
cargo test --release -p mmcad-render
cargo test --release -p mmcad-cli --features compare --test compare_cli
node tests/compare_wasm.mjs   # Native == WASM; the build commands are at the top of the file
```
