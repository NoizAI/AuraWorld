---
id: worldbuild/session-api
version: 1
note: API.md of the single-session world builder: the workbench instruments and the four files. Scene-independent.
---
# Workbench reference

## The instruments

```
{help}
```

Every instrument prints numbers and, where a picture helps, writes one bounded JPEG under
`analysis/`. `./wb align` is the ruler: it projects the built world through the trace's camera
and compares each traced instance with its own pixels. It marks a row OFF when the evidence and the
world disagree by the evidence's own scale:

| kind | measured | OFF when |
|---|---|---|
| upright | base point (centre of the lowest part) vs (u, v_base); top row vs v_top | base outside the traced width, or more than one traced width off the contact row (not checked when `base_hidden`) |
| mound | projected box vs traced box | IoU < 0.5 |
| box | projected box of the walls vs the corners' box; each corner vs the nearest built corner | IoU < 0.5, or a corner further than 1/4 of the structure's traced extent |
| segment | each built end vs the traced end | an end further than 1/4 of the traced span |
| aggregate / background | visible pixels of the item inside its traced box | they fill < 50 % of it |
| region | visible meshes `<region-id>/...` vs the traced outline (minus what stands in front) | < 50 % covered, or < 50 % of them inside |
| skyline | top edge of the render vs the traced crest | reported, not gated |

`./wb probe --full` designs the harness's preview cases (camera moves, a new subject, joints), renders
them through your world and lists each finding; `./wb probe` re-renders only the failing frames (fast)
and marks each hole. A hole or a downward look without ground may be accepted in `notes.json.probe`;
a camera inside geometry, a subject through a mesh or an empty view must be fixed.

`./wb review` is the check the ruler cannot make: a separately configured reviewer compares the
render with the photograph for shape, continuity and surface boundaries. Ask once your own checks
pass (the command enforces this). At most one request per BUILD and three sent calls overall,
including technical failures. The snapshot it judged is kept in `review/<n>/` (files, pictures, findings).

Rows with `in front:` name what owns those pixels in the render, which separates "misplaced" from
"hidden by something that should be behind it".

## The camera volume

`layout.camera_volume` (set by the build, not by measure.py): `ground` polygon (metres, GT camera
frame) the eye may stand over, `eye_above_ground` [low, high], `yaw_deg` (0 = the photograph's
heading, +90 = turned left), `pitch_deg`, `fov_scale` (x the photograph's fov). `./wb probe --volume`
checks the entire volume. When `source/failed-views.json` is present, `./wb probe --failed`
replays only the blocked camera positions and open views from the previous audit. The final
audit verifies the full volume. Extend the terrain beyond the polygon to cover the sightlines.

## references/views.json — anchor views

```json
{{"views": [{{"id": "behind", "eye": [0, -3, 0.1], "target": [0, -13, 0.0], "fov": 70,
             "generate": true, "note": "the ground surface continues behind, same look as the photograph"}}]}}
```

`eye`/`target` in metres (`./wb unproject` gives ground heights), `fov` horizontal degrees; every view
must lie inside the camera volume. A view is generated when `generate` is true and no reference
exists for exactly that eye/target/fov/note: change any of them to ask again. `./wb views` renders all
views; `./wb ref <id>` compares one with its generated reference.
Each camera position permits at most three charged generations, including inherited, failed and
uncertain sends. Names and notes do not reset the count; see `settings.json.reference_attempts`.
Review major structure, counts and significant offsets; minor offsets and natural outline differences
are acceptable. At the cap, adapt only GT-invisible completion with before/after GT evidence, or
set `generate: false` and a `discarded` verdict with a reason. Discarded references stay in history
but are excluded from delivery; retain the other accepted references.

## trace.json — the evidence (schema: `trace.schema.json`)

Pixels of the full photograph. Sections: `title`, `style`, `camera` {horizontal_fov, horizon_row,
eye_height, evidence}, `scale_checks` (things of known height: u, v_base, v_top, height),
`terrain` {extent [x0,x1,y0,y1] m, rolling, features}, `regions` (strips with widths_px, or areas;
surface ground|water), `items`, `subject`, `sites` (the GT camera {x:0,y:0} first), `skyline`,
`backdrop`, `rules`, `visibility_regions`, `open_regions`, `focus_regions`, `assembly_relations`.

An item: {id lowercase-hyphen, label, salient, scope observed|inferred|declared_completion|background,
representation individual|aggregate, count, evidence, instances}. An instance:

- `upright` {u, v_base, v_top?, width_px, base_hidden?, on?} — anything standing on the ground
- `mound` {box [u0,v0,u1,v1], on?} — a lump; v1 is its contact row
- `box` {corners {lfg, rfg, lft, ...}} — a rectangular structure; l/r its own left/right, f the
  face toward the camera, b the far face, g ground, t wall top; at least four corners
- `segment` {a, b} — a span between two ground contacts
- `point` {u, v} — a small thing at a contact pixel
- `metric` {position [x,y], size, yaw} — unseen completion only, in metres

For an upright, mound, box, point or segment resting on a measured horizontal surface,
use `support_z` instead of `on`. It is the support elevation in metres relative to
the GT camera (positive above the eye). State the scale or geometry evidence in
the item. Contact pixels must intersect that plane in front of the camera.

`salient` items must trace exactly `count` instances. `attributes` are free values passed on to
`world.js` (colours, tier counts, extra pixel points).

## measure.py — this scene's measurement

`./wb measure` runs `measure.py` in a sandbox with `trace.json` and your
`analysis/*.json` and `analysis/*.py` files. After a successful measurement, read
the layout from `.wb/layout.json` and the report from `.wb/measure.json`.
The default calls `measure_trace`. Use `refine` for scene-specific adjustments.
Keep the camera and every traced instance intact.

## program/world.js — the world

```js
import * as THREE from './vendor/three.module.js';
import {{addTerrain, groundAt}} from './measured-terrain.js';
export function buildWorld(layout) {{
  const root = new THREE.Group();
  root.userData.meta = {{}};              // one entry per mesh: {{scope, collision, motion: 'fixed'}}
  addTerrain(root);                      // the measured ground; groundAt(x, y) is its height
  // layout.items[item].instances[i]: base / center / a,b / corners, width, height, yaw ... in metres
  // layout.scene: whatever measure.py put there
  return root;
}}
```

- Metres; X right, Y forward from the GT camera, Z up. Cylinder, cone and capsule geometries are
  built along Y: rotate X by PI/2 for vertical parts.
- Name every mesh `<item>/<instance>/<part>` (a one-instance item may use `<item>/<part>`), regions
  `<region-id>/<part>`; names are how align finds what you built. Unique names; ordinary Mesh only
  (no InstancedMesh); at most 30,000 triangles per mesh and {max_triangles} in total.
- `root.userData.view` (optional) uses normalized RGB arrays for both `background` and `fog.color`,
  with three numeric components from 0 to 1. For example:
  `{{background: [0.78, 0.83, 0.87], fog: {{color: [0.78, 0.83, 0.87], near: 80, far: 400}}}}`.
  CSS colour strings and THREE.Color objects are not accepted in these fields; `near` and `far`
  are distances in metres. Leave `lights` unset (the engine's default light is the one colours
  are checked under). `root.userData.joints` only for moving parts.
  Each joint should provide `label`: a short, plain display name for the moving part, used in VIDEO
  captions. Keep pivot inference, implementation limitations and validation evidence in `meaning`
  or build notes; those are engineering records, not instructions to the video generator.
  The Python `world.joint` API accepts the same optional `label` field.
- Colour: MeshStandardMaterial with one representative, recognisable colour per kind of surface,
  sampled from a patch of that surface alone (`./wb sample`), or the matching tier of
  `layout.items[id].gt_palette` / `layout.regions[id].gt_palette` ({{low, mid, high}} medians of the
  traced core pixels; `gt_color` is the overall median, which for a mixed area is the colour of
  nothing in it). `./wb colour` lists neighbouring pairs that the photograph separates by at least 10
  (CIE76) but the render keeps within half of that (INDISTINCT); its per-group difference from the
  photograph's average is a check on the tone, not a target.
- Patterns (optional): `program/patterns.js` paints seeded canvas textures (`speckle` spots,
  `streaks`, `boards`, `tiles`) for `map`; write your own painter with the same `canvasTexture` when
  none fits. No textures from files, no loaders, no randomness without a fixed seed, no animation.
- Never add the photograph's subject or any mesh named `subject...`: the harness draws subjects.
- Do not edit `program/index.html`, `program/shell.js`, `program/vendor/` (hashed) or
  `program/measured-terrain.js` (rewritten by every ./wb measure).

## notes.json — your verdict (schema: `notes.schema.json`)

```json
{{"verdict": "PASS | REWORK", "summary": "what the world is now",
 "next_steps": "required with REWORK",
 "alignment": {{"<item>/<instance> or <region>": {{"status": "accepted", "reason": "zoom shows ..."}}}},
 "colour": {{"<group>|<group>": {{"status": "accepted", "reason": "..."}}}},
 "references": {{"<view id>": {{"verdict": "consistent | accepted | discarded", "reason": "..."}}}},
 "review": {{"request": 1, "digest": "<snapshot digest>", "findings": {{"f1": {{"status": "fixed", "how": "..."}},
            "f2": {{"status": "not_fixed", "why": "..."}}}}}},
 "volume": {{"status": "accepted", "reason": "only if a remaining open view truly cannot matter"}},
 "probe": {{"<case id>": {{"status": "accepted", "reason": "./wb probe: ... at the far edge, ..."}}}},
 "evidence_changes": [{{"what": "...", "why": "zoom analysis/zoom-x.jpg shows ..."}}]}}
```


## Persistent native actors

For npc_request.mode=none, leave all background subjects still and omit npcs.json.
For dynamic mode, deliver npcs.json. Use the requested IDs for moving subjects.
Leave other subjects in the static geometry. The schema is
worldharness-npcs-v1, tick_hz=120, actors=[...]. A role has a stable id, dynamic=true,
kind, entities (existing native member ids), pivot (XYZ at supported ground), forward
(unit XYZ horizontal, default [0,1,0]), path (at least two distinct XYZ ground root
points, first exactly pivot), area (XY activity polygon), speed_m_s,
acceleration_m_s2, turn_deg_s, radius_m, height_m, stride_m, step_height_m,
dwell_s=[min,max], limbs, optional attention and optional gait_channels. Keep named role identity and count.
The fixed-tick controller walks the path back and forth, observes at destinations,
turns with bounded angular speed, and yields to other declared roles. It runs offscreen.
Path support and radius clearance are measured; do not route through solid geometry.
Align the first path segment with the actual rest-facing direction for forward travel.
The controller dwells at every waypoint and reverses at endpoints; size routes for the
intended continuous travel time. stride_m is a full same-limb cycle distance, not one step.

Each limb declares hip, knee, ankle (rest world XYZ), upper/lower/foot (disjoint entity
id lists), phase in [0,1). These are two-bone articulated chains with planted feet,
not a rigid-body slide. Use actual segmented meshes at their declared rest joints,
bent enough for the chosen stride. Preserve segment lengths and connect endpoints;
keep foot meshes at the ankle and touching the support. A gentle rest bend provides
reach slack. Opposite limbs may have phase 0 and .5. Shorten stride if IK is unreachable.
NPC members must be collidable so the actual rendered motion is collision-checked.
The optional attention assembly has entities, pivot, axis and degrees (0..30).
Optional gait_channels animate rigid groups with the traveled gait phase. Each declares
entities, pivot (rest world XYZ), axis (nonzero), amplitude_deg (0..45, exclusive of 0),
and phase in [0,1); a .5 phase difference gives opposing swings. Members must belong
to the actor and not overlap limbs, attention or other channels. Channels ease from
rest and settle when walking stops; they are independent joints, not a hierarchical
skeleton. Preserve attachments and inspect continuous motion, not only sampled poses.
All configuration belongs in the scene asset, not an ad-hoc browser animation.
The initial pose at world time zero is exactly the original rest geometry. Splitting
rig parts must preserve the initial silhouette, scale, placement and member identity.

For scenes with moving actors, ./wb audit and ./wb review include motion probes. The reviewer receives
sampled current motion sheets; review conclusions must distinguish sampling from
full motion quality. Inspect speed, attachment, support and stepping from useful
views yourself. Delivering a head turn does not satisfy requested locomotion.

Explicit proxy root motion: a role may declare motion_mode="root" when the operator
wants trajectory/speed constraints with detailed articulation deferred downstream.
Use limbs=[]; stride_m is optional and attention is not animated. The whole assembly
moves/turns rigidly under the same persistent navigation clock. Do not reconstruct
a rig for this mode. Path support, speed, collision and visibility remain mandatory.
Without an explicit mode, existing articulated assets keep their current behavior.

## Coordinated human contact, climbs and steps

For a calibrated climb-to-level transfer, optional body_lean_degrees supplies one angle per path
point (0 upright, up to 55 degrees forward). Check clearance for the tilted head and body, then
ease upright at the landing; a vertical root capsule alone does not establish body clearance.
For coordinated supported human actions, deliver a simple reproducible limb/contact controller as
part of the scene's production capability. Prefer a compatible tested recipe; otherwise calibrate
two-segment limbs, alternating releases and placements, fixed support anchors and weight transfer.
Reuse generic stepping and seating logic across scenes, with scene-specific support heights, foot
placements, reach and clearance. A standing person has nearly straight legs; steps lift the swinging
foot while the supporting foot holds. Short approaches and retreats also need steps rather than
rigid translation. For seating, establish foot support, then lower with hip and knee flexion onto
the actual bearing surface, keeping arms relaxed unless the action declares a hand contact.
Do not copy another scene's action coordinates or treat its validation as evidence for this scene.
For climb/step connections the installed `contact-step-v2` controller reads `contact_animation`:
four limb schedules (`left_foot`, `right_foot`, `left_hand`, `right_hand`) containing normalized path
`phase`, world `point`, source `entity` and `planted`. A planted interval holds one world point;
movement explicitly releases it. Bind anchors to the existing geometry.
Also provide a world `pelvis` curve (normalized `phase`, XYZ `point`) and `support_phases`
(`start`, `end`, `foot`, `kind` ascent/transfer). The supporting leg bends then extends as the other
leg lifts and advances; exchange their roles each step. Do not advance both feet to one level and
leave both knees continuously bent. The controller uses .27-height thigh/shin and .23-height upper/
lower arm segments; calibrate the pelvis to those lengths. Test the alternating extension over the
climb, not just a final standing pose. The completed stance settles toward straight legs and relaxed
arms. `free_balance_from_phase` declares the supported transfer where free hands are appropriate.
Test reach, sliding, support, clearance and the rendered transition before claiming the capability. Keep coordinates in
the scene assets; save passing action instances through the harness action library with the actual
evidence tier. Do not infer visual approval from program checks. If a different action needs a new
controller, implement and test that simple logic before declaring it executable; root-only motion
and a future video prompt do not substitute for coordinated contact logic.
