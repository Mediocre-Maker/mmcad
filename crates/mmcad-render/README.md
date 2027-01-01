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
- PNG files with a palette, grey or RGB pixels, with or without alpha, up to 8 bits per channel and not interlaced. Width and height must equal `size`. Checksums are verified. A picture with millions of colours or with many empty compression blocks can take up to a minute, or 1 GB of memory, before it is refused.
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
- Both apply to the model and to a reference `.glb`. A name that no file has is an error. A name that only one of the two has is listed in the report under `not_found`, `model` or `reference`: a part that is gone from the model shows up there.
- At most 1024 entries in `hidden`.

## Sweep

```json
{ "sweep": { "from": 0, "to": 360, "step": 1 }, "morphs": [], "hidden": [] }
```

A sweep turns the model alone and lists the steps at which the picture changes suddenly: a part that switches on, or a morph that jumps. It needs no reference, and `views` may be left out.

There are three kinds of jumps:

- **Parts that switch** (`hidden`). Each step in which a part comes or goes is drawn twice from the same camera, with the parts of before and of after. Nothing turns between the two images, so every pixel that differs belongs to the switch. It is a jump from `min_px` pixels on, however thin the part is, and also if it switches in every step.
- **Morphs that jump.** The same two images, with the weight that the morph would have if it had only glided: at most 1.5 times as far as in each of the two steps before, or in each of the two steps after, and in the same direction. So a glide may start, end and turn back, but a jump that a glide leads to or that glides on afterwards is found. It is a jump from `min_px` pixels on, not counting what an edge explains that moves by one pixel, or if a cell changes by at least `min`. Thin lines that fold away are found, and a weight that goes back and forth in every step is a jump in every step.
- **Surfaces that come out at once while turning**, for example where two faces cross. Turning moves every edge a little, so a cell normally changes about as much as in the three steps before and after. It is a jump if it changes more than three times their median plus `min`. Surfaces that flicker in every step, such as two faces in the same place, look usual here and are not found.

Images are compared by material, in a grid of 32 x 32 cells. A part without a material goes by its mesh or node name. A part that switches in front of the same material is not seen inside the outline, and neither is a line that is thinner than a pixel; raise `size` or use a `frame` for the latter. Such steps are listed in `sweep.unseen`, so no jumps does not mean that nothing has switched. What comes and goes between two steps is neither found nor listed; use a smaller `step`.

| Key | Meaning |
|---|---|
| `from`, `to`, `step` | Degrees of yaw, 4 to 3600 whole steps. Default 0, 360, 1. |
| `pitch` | Default 0. |
| `size` | Image size in pixels. Default 512. Below 256 the cells are so small that turning alone can look like a jump. A sweep at 4096 takes up to 1.8 GB of memory. |
| `min` | Smallest change that counts, in percent of a cell. Default 25 per degree of `step`, within 10 to 60: that is how far turning alone can move an edge of a model that fills the image. Lower it to look for smaller changes; thin faces seen edge-on then show up too. |
| `min_px` | Smallest change that counts when parts switch or morphs jump, in pixels of the whole image. Default `size` / 16, which is 32 at the default size: a line 1 pixel wide and 32 long. |

`sweep.jumps` in the report gives for each jump `from`, `to`, the middle of the worst cell `px`, how much of it `changed` and what is `usual` there (percent), the number of `cells`, and the most frequent changes as `materials` `[before, after]`. `parts` and `morphs` name what has switched or jumped, up to 8 each; both are empty for a jump of the third kind. For the first two kinds `changed` leaves the turning out, and `usual` still has it. Only changes of shape, visibility and material are seen, not of textures or vertex colours.

The image is that of `frame` if there is one, otherwise it fits the bounding sphere of the model with the morph weights stored in the file. Nothing outside of it is seen. `sweep.unseen` lists the steps `from`, `to` in which `parts` switch or `morphs` jump but less than the limits above shows in the image: behind other parts, in front of the same material, or outside of the frame. A morph counts here if it jumps by at least a tenth of its range. These steps never fail a run.

`sweep.clipped` lists the yaw ranges `[first, last]` in which the model leaves the image. Without a `frame` that fails with `compare_clipped`; with one it is only reported, because a close-up cuts the model on purpose.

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
- A model that reaches outside the image fails with `compare_clipped`. With `frame` or `camera`, cutting the figure is allowed on every side of the image where the reference is cut as well. With `clip`, only the part of each side that lies in the window counts, for both. A model that ends exactly at the border has not left the image, but that border is not a contour for it: if the reference ends just before the border, `outline_max` is large. What lies completely outside the frame is not checked.
- Without `--limits` the numbers are only reported: apart from `compare_clipped`, the result is `ok` however different the models are.

Exit codes: `0` passed, `1` usage or file error, `2` a limit failed or could not be measured.

## Overlay colours

Grey: same region. Blue: only the reference. Orange: only the model. Magenta: both, but different regions.

## Limits of the reader

- Skinned meshes are placed by their joints at the pose stored in the file; animations are not played.
- Surfaces are drawn opaque and two-sided; textures and transparency are ignored.
- Per file, after expanding shared meshes: 2 million triangles, 4 million vertices, 100,000 parts, 16 million morph target vertices, 500,000 joints, 4 joint sets per vertex. The file may have 256 MiB, of which 32 MiB JSON.
- One run may take 40 billion pixel visits. Placing the models (vertices, morph targets, entries of `hidden`) counts as well, and so do name patterns by their length and that of the names. The sum is worked out before anything is drawn, so a run that is too large fails early. It is enough for more than 500 views of a 250,000-triangle model and its reference at 1024 px, or for a sweep of 360 steps at 2048 px. A separate limit of the same size holds for boundaries between regions; 60 pairs of touching regions in 360 views stay below it.
- Sparse vertex and joint indices, external buffers and compressed meshes are refused.

## Tests

```sh
cargo test --release -p mmcad-render
cargo test --release -p mmcad-cli --features compare --test compare_cli
node tests/compare_wasm.mjs   # Native == WASM; the build commands are at the top of the file
```

## Shaded previews: `mmcad render --camera`

A second opt-in command draws the model itself, for a quick look while a shape is being changed. It uses the CPU only and needs no window, driver or server. It is a preview, not a reference: a game engine or an offline renderer stays the judge of the final look.

```sh
cargo build --release -p mmcad-cli --features shade
mmcad render model.glb --camera camera.json --shade shade.json --out pictures --aux id,depth,normal,clay
mmcad render model.glb --camera camera.json --pick 349,609 --json
```

One run draws all views of the camera file. Every picture of a view comes from the same visibility buffer, so the shaded picture, the part IDs and the answers of `--pick` agree pixel by pixel. The number of threads never changes a picture. Without `--camera`, `mmcad render` draws scripts as before.

| Flag | Meaning |
|---|---|
| `--out` | A directory, which gets one `VIEW_KIND.png` per picture, for example `front_color.png` and `front_id.png`; or one `.png` file when there is a single picture. |
| `--aux` | [More pictures](#auxiliary-pictures) of the same views. |
| `--pick X,Y` | Which parts are at a pixel, counted from the upper left corner. May be repeated. Works without `--out`. |
| `--morph NAME=W` | Weight of a morph target in every view, in place of the one in the camera file. May be repeated. |
| `--only PATTERN` | Only the views whose name fits, such as `--only 'turn_*'`. |
| `--threads N` | Default: one per core, at most 8. Large pictures are drawn a few at a time, so that the views in progress take about 2 GB at most, besides the model and its textures. Pictures are written as soon as they are finished and not kept. |
| `--json` | One JSON object with the written `files`, the size and the picks of each view, and the time. |

Patterns that fit no part are listed as `unknown_parts`, and morphs that the file lacks as `unknown_morphs`. They are not errors, because one camera or shade file may serve several models.

`--pick X,Y` lists every part below that pixel once, from front to back. The first one is the part that the pictures show. `behind` is the distance to the first one. Parts that the view hides are listed under `hidden`. Each entry gives part, material, point (`rest` is the same point without morphs), normal, base colour, vertex paint and texture coordinates. With an even number of samples, the sample right below the middle of the pixel answers.

### Auxiliary pictures

| Name | Picture |
|---|---|
| `id` | One flat colour per part, black where nothing is. `parts` in the `--json` output gives the node and material of each colour. Use it to find or cut out a part. |
| `depth` | 255 at the nearest point of the view down to 40 at the farthest, 0 where nothing is. Each view has its own range, so the values are not lengths and do not compare between views; `--pick` gives points and distances. |
| `normal` | Normals as the camera sees them: red is right, green is up, blue is towards the camera, and 128 is zero. |
| `clay` | One material under a fixed light, to judge the shape without colours. |
| `base` | The colours without light and lines. |
| `paint` | The vertex colours as stored (linear red, green and blue as 0 to 255), black where a part has none. |

Except for `id` and `depth`, which take one sample per pixel, pictures are averaged over the samples.

### `camera.json`

Lengths are in the unit of the file with Z up and the front at -Y, as in `views.json`. glTF files, including those mmcad exports, are in metres.

```json
{
  "size": 1024, "center": [0, 0, 1.6], "height": 0.7,
  "views": [
    { "name": "front" },
    { "name": "three_quarter", "yaw": 35, "morphs": { "turn": 1 }, "hide": ["front_only*"] },
    { "name": "portrait", "yaw": 20, "pitch": 5, "fov": 30 }
  ]
}
```

| Key | Meaning |
|---|---|
| `size` | Width and height of the picture in pixels, 16 to 4096, as one number or as `[width, height]`. Default 1024. Each side times `samples` may be 8192 at most. |
| `center`, `at`, `height` | The point that is seen at the pixel `at` (default: the middle), and the length that the picture height shows there. A view may have its own. Without them, the picture fits the bounding sphere of the model as an orthographic camera sees it; with a wide `fov`, give a `height`. |
| `fov` | Vertical field of view in degrees. The camera moves so that `height` still fills the picture at `center`. Without it, the camera is orthographic. |
| `yaw`, `pitch`, `roll` | As in `views.json`. |
| `hide`, `morphs` | State of the model in this view. Name patterns match node, mesh or material. |
| `overlay`, `decal` | More parts for the lists of `shade.json`, in this view only. |
| `paint` | How vertex colours are read: `[{"parts": [...], "shade": [r, g, b, a, constant], "no_line": [[...], ...]}]`. Without it, red is the shade. |
| `textures` | Material name to PNG file, next to the camera file, in place of the texture in the model. |
| `light` | Direction towards the light in this view, in place of the one in `shade.json`. |

### `shade.json`

```json
{
  "samples": 2,
  "background": "#cdd0d2",
  "shade": [0.72, 0.62, 0.6],
  "materials": [{ "names": ["metal*"], "shade": [0.45, 0.55, 0.65] }],
  "light": { "direction": [0.75, 1, 1], "step": [0.12, 0.2], "no_shadow": ["hair*"] },
  "unlit": ["eye*"],
  "lines": {
    "color": "#1c1210", "opacity": 0.9, "width": 2.5, "blur": 0.5,
    "color_step": 30, "crease": 45, "depth_step": 12,
    "rules": [{ "parts": ["hair*"], "crease": 22 }],
    "quiet": ["eye*"]
  }
}
```

Every key is optional. Colours are written as `"#rrggbb"`. Lists of parts hold name patterns that match node, mesh or material.

| Key | Default | Meaning |
|---|---|---|
| `samples` | 2 | Samples per pixel and axis, 1 to 4. |
| `background` | `"#cdd0d2"` | Background colour. |
| `shade` | `[0.72, 0.62, 0.6]` | Multiplier of colours in shade: red, green, blue, 0 to 4. |
| `materials` | none | [What sets some parts apart](#parts-with-rules-of-their-own), at most 255 entries. |
| `light` | none | Without it, no light is computed and only paint makes shade. |
| `paint_shade`, `paint_lit` | none | `[from, to]` for vertex paint, which goes from 0 to 1: above the first range it is in shade, below the second one it is lit, whatever the light says. |
| `unlit` | none | Parts that keep their own colour. |
| `overlay`, `decal` | none | Thin parts that lie on the others and get no lines, such as eyebrows or seams. Lines are drawn below an overlay and on top of a decal. They must lie slightly in front of the surface; in exactly the same plane they are not seen. |
| `overlay_outside` | 1 | Multiplier of the colour of overlays where nothing is behind them, 0 to 4, for example to darken strands beyond the figure. |
| `lines` | none | Without it, no lines are drawn. |

#### Parts with rules of their own

`materials` is a list of entries such as `{"names": ["coat*"], "shade": [0.6, 0.6, 0.7], "inside": "#402030"}`. Each property is decided by the last entry that fits the part and names the property; entries that leave it out do not count.

| Key | Meaning |
|---|---|
| `shade` | Multiplier of the colours in shade. |
| `paint_shade`, `paint_lit` | Ranges for vertex paint, in place of those of the file. |
| `light` | `false`: the light does not matter here, only paint makes shade. |
| `inside` | Colour of faces that are seen from behind, such as the lining of a coat. |
| `cull` | `true`: faces that are seen from behind are not drawn, and `--pick` passes through them. They still cast shadows. |

| Key of `light` | Default | Meaning |
|---|---|---|
| `direction` | `[0.75, 1, 1]` | Towards the light, as the camera sees it: right, up, towards the camera. |
| `step` | `[0.12, 0.2]` | Cosine of the angle between the surface and the light at which shade ends and at which full light begins. Close values give a sharp edge. |
| `shadows` | `true` | Parts cast shadows on each other. |
| `cast` | all | The only parts that cast a shadow. |
| `no_shadow` | none | Parts that cast none, also when `cast` names them. |

| Key of `lines` | Default | Meaning |
|---|---|---|
| `color`, `opacity` | `"#1c1210"`, 0.9 | |
| `width`, `blur` | 2.5, 0.5 | In pixels. |
| `outer` | as above | `opacity`, `width` and `blur` of outlines, for example `{"width": 4}`. |
| `color_step` | 30 | A line where the colours of neighbouring samples differ by more than this, 0 to 255. |
| `crease` | 45 | A line where the surface bends by more than this many degrees. |
| `depth_step` | off | A line where the depth jumps by more than this many pixels. In perspective, the length of a pixel at `center` counts. |
| `outer_step` | off | The same, but the line counts as an outline. For an arm in front of the body. |
| `depth_reach` | off | For `depth_step` and `outer_step`: compare points that lie up to this many pixels to both sides, and draw the line that wide on each side of the jump. A part thinner than that is covered by one line. Without it, neighbouring samples are compared. |
| `strength` | 1 | Multiplier of the opacity of lines, 0 to 1. Meant for `rules`. |
| `between` | none | Different parts of this list have a line where they meet, such as fingers of one colour. |
| `rules` | none | Other values of `color_step`, `crease`, `depth_step`, `outer_step` and `strength` for some parts: `[{"parts": [...], "crease": 22}]`. The last one that fits holds. `null` switches a cause off. Between two parts, `color_step` and `crease` take the smaller value of the two, so one part is enough for a line and both must be `null` for none; the others belong to the part of each sample. |
| `quiet`, `quiet_reach` | none, 1.5 | Parts without lines on them and this many pixels around them. |
| `quiet_except` | none | Parts that keep their own lines within that distance. |
| `mask_from`, `mask_grow` | 0.5, 0 | A `no_line` value of the camera file above `mask_from` removes lines, and the mask grows by `mask_grow` pixels. |

The outer contour of the figure is always drawn.

### Limits

- PNG textures only; a file with others is refused. The textures in use at the same time may have 268 million pixels together, which is sixteen of 4096 x 4096. Textures that several views show stay in memory for the whole run; those of a single view are read when it is drawn, and fewer views are drawn at a time when they are large. Images that share their bytes count once.
- A texture replaces `baseColorFactor` instead of being multiplied by it, and the first texture coordinates are used.
- No transparency, no animation clips, no points and no lines.
- For `inside` and `cull`, a node that mirrors its mesh keeps the front of the mesh, as glTF asks. A joint that mirrors a skinned mesh does not.
- A mesh without normals is drawn smooth.
- A key that is used twice in one object of a JSON file is refused.
- With `fov`, a view is refused when a visible part reaches behind the camera, for example a floor that runs on below it. Nothing is cut off at the camera. Hide the part, or use a smaller `fov` or a larger `height`. Hidden parts may be anywhere.
