---
id: worldbuild/session-task
version: 1
note: Scene construction task and feedback for the current call.
---
# Reproduce this photograph as a 3D world

`reference.jpg` (768 px) and `reference_detail.jpg` (its quarters) show the place. The full
photograph is {width}x{height} pixels; every pixel coordinate you write or read is in those
pixels. It is in `source/gt.bin`; look at it through `./wb zoom`, never by opening the file.

Consult the relevant sections of `API.md` as needed for file formats and tools.

## This call

{continuation}

{notes}

## Delivery

Use `settings.json` for the requested features. Inspect the photograph and the rendered
scene. Work in batches, using focused checks on the areas you changed. Complete the
enabled review, save your responses, run `./wb check` and hand off the files.

The harness runs the full delivery audit, including camera coverage and motion, after
handoff. Use `./wb audit` only to diagnose a problem that needs a full reproduction.
Never approve the world or start video production. Use REWORK with specific next_steps
for required reference generation, technical or budget limits, or requested diagnostics.

## Exploration

Deliver `exploration.json` beside trace.json for proxy planning, including useful destinations even
when the operator has not named them. Incorporate any explicitly requested destinations.
This is a scene-owned production asset, not prose: schema `worldharness-exploration-v1`, with lists
regions, connections, routes, motion_targets. Every record has a unique id. Regions require an
XYZ foot-level anchor, positive radius and a useful description. Connections require from/to region
ids, mode (walk, step, climb), a continuous XYZ root path with at least two points, and actual
contact_entities ids from the world. Endpoints must reach their region anchors within the radius.
For routes with coordinated human contact, climbs or steps, follow the contact controller
requirements in API.md. Bind each supported path to the geometry in this scene.
Routes require region ids, connection ids, XYZ look_at, description; optional contents, viewpoints,
positive weight, min_duration, gt_start and required. Viewpoints use exactly first_person/external;
contents use camera_exploration, human_environment, human_object, animal_nature, new_object, physics,
scene_control or transition. Do not substitute informal category names. Produce distinct observation routes
around the requested destinations, using only completed reachable space. Choose short route
fragments that fit a production clip; do not require every route to begin at the GT camera.
For each destination the operator explicitly requires exploring, mark at least one feasible route
to it `required: true`. Keep alternative routes optional and use weights for variety. Do not mark
every alternative required; the batch allocator reports incompatible coverage before a model call.
Treat routes as spatial capabilities and observation goals, not frozen shot scripts. Supply connected
front, side and rear alternatives, useful reverse/return traversals and supported local observation
space where feasible. A recommended external camera position is not a viewpoint permission.
Routes default to both first_person and external. Restrict a viewpoint only for a measured support,
clearance or visibility limitation; record `viewpoint_constraints` mapping each excluded viewpoint to
a concrete reason and evidence. Do not exclude first_person merely because camera_eyes are elevated.
For elevated supported routes provide the actual root connection and check eye-height clearance;
do not invent a flight to bypass missing space. Record needed completion when access is infeasible.
Motion targets require `entities` (a list of existing member entity ids), XYZ `pivot`, `kind` and
`max_displacement` (greater than zero, at most 5 m).
Only group parts of the same independently moving instance; preserve original count and pose.
Do not change GT-observed geometry to make a route fit.

## Define control capabilities while building

Infer plausible independently controllable assemblies from the observed structure and ordinary
mechanical use; the operator need not list them. Inventory them before final geometry, so moving
members, carried components and movable assemblies are complete solids rather than decorative faces.
Deliver controls.json with schema worldharness-scene-controls-v1, policy explicit, movable_parts
(list of free entity ids), and operations. Each operation has id, joint (an actual exported joint
name), complete members, limits matching that joint, description, approach (supported XYZ foot point),
and contact (XYZ interaction point). Export the real joints and set every member's motion to its
joint name. Keep the zero pose identical to the observed closed/rest pose. Record inferred pivots
and hidden completions honestly. Check the whole motion range for collisions, support and clearance;
only publish feasible bounded motion. Do not move one fragment of a rigid assembly independently.
Include a candidates list identifying enabled, fixed and unsupported assemblies with reasons.
If none is reasonably controllable, return empty operations/movable_parts with a concrete none_reason.
Missing inventory is incomplete delivery for new builds; inventing motion without geometry is not a
substitute. The inventory travels into the planner brief and limits which parts it may move.

## What has to be true at the end

1. `trace.json` holds evidence for **every separately visible object** in the photograph, each as
   its own instance with its own pixels: every upright you can tell apart, every distinct solid you
   can tell apart, every structure with its visible corners, every span with its two ends. Use
   `representation: "aggregate"` only for a mass in which individuals truly cannot be told apart
   at the photograph's resolution (a far hillside of crowns), and say so in its evidence. Regions
   trace the ground surfaces (paths, water, clearings); `skyline` traces the far crest; `sites`
   name where a camera can stand. Read the pixels from zooms, not from the 768 px picture.
2. `./wb measure` passes, its scale checks measure their known heights, and `analysis/plan.jpg`
   (top view) is a plausible layout of the place.
3. `program/world.js` builds every traced instance (meshes named `<item>/<instance>/<part>`),
   every region (meshes named `<region-id>/...`), the far background, and a world that continues
   behind and beside the camera.
4. Every kind of surface has one clear, recognisable colour taken from the photograph, so that a
   glance distinguishes neighbouring materials; and `./wb colour` shows no
   INDISTINCT pair (an accepted pair needs a reason in `notes.json.colour`).
5. `./wb align` shows no OFF row that you have not either fixed or accepted in
   `notes.json.alignment` with a reason you checked in a zoom or compare. Fixing means changing
   the world; or, when a zoom shows the evidence itself was wrong, changing `trace.json`
   (recorded in `evidence_changes`), re-measuring and re-aligning.
6. The camera-volume check (run by the delivery audit) has no unresolved open view
   and no eye inside geometry; every generated reference view has a verdict in `notes.json.references`.
7. `./wb compare` of every important structure and of each part of the frame (left, centre,
   right, near, far) shows the same things in the same places; `./wb preview` shows no hole, no
   floating part and no edge of the world from the away views.
8. The full moving-camera probe (run by the delivery audit) has no finding
   left: the camera never enters geometry and no subject passes through a mesh; a hole or a
   downward look without ground is fixed, or accepted in `notes.json.probe` with a reason you
   checked in `./wb probe` (where it is, why the video will not show it).
9. When enabled in settings.json, a peer review of the finished world (below) is answered in `notes.json.review`.
10. `./wb check` passes with `notes.json` verdict PASS. Only the harness can accept a delivery.

## The camera volume and the order of work

Cases will film this world from anywhere inside its camera volume (`layout.camera_volume`, also in
TASK's `./wb measure` output): walking forward and back, sideways, turning all the way round,
raising or lowering the eye, looking up and down, zooming in and out. The world has to be complete
for all of it, not only for the photograph's view. Work in this order:

1. **The photographed view.** Trace, measure, build, align and colour what the photograph shows.
   The photograph is the authority there.
2. **The extension.** Continue the place over the whole volume and as far as it can see: first what
   the photograph shows partly (a path, water, a terrain line, a wall continue beyond the frame, from
   the measured layout), then what it cannot show (behind and beside the camera), inferred from the
   kind of place and marked `declared_completion`, then the distant surroundings all round.
   The volume check tests sampled views for missing ground and tests camera eyes for geometry
   intersections. The ground must reach under every allowed eye. If the audit supplies
   `source/failed-views.json`, repair the reported positions or views and run
   `./wb probe --failed`. Use `./wb probe --volume` only to diagnose an unsaved coverage issue.
3. **Reference views.** If `settings.json.references_required` is false or absent, skip steps 3 and 4.
   Do not request generated views in that mode. Otherwise define 3-6 views in `references/views.json`
   (turned round, both sides, walked forward, zoomed in / out, raised) with `generate: true` and a
   short `note` of what that view must show, check them with `./wb views`, and end the call. The
   harness renders each view of your world and has an image model turn it into a photograph of the
   place from there; the next call finds them in `references/<id>/generated.jpg`.
4. **Builder reference self-review, view by view** (`./wb ref <id>`): compare the full-resolution
   master in `source/references/<id>.bin` with the proxy and GT. Judge major subjects' approximate
   structure, countable quantities, relative positions and overall scale. Counts must agree;
   significant displacement or a changed major layout needs repair. Small offsets, texture details
   and natural silhouette variation are acceptable; do not require exact organic outlines.
   Record `consistent` or `accepted` with evidence in `notes.json.references`. Keep accepted images.
   This is your self-review, not another independent model call.
   For a rejected image, improve its `note` and request regeneration, keeping the stable view id.
   Each camera position permits at most THREE image generations, including inherited and failed
   sends; `settings.json.reference_attempts` reports counts. Changing names, notes, target or fov
   does not reset that allowance. Do not move the camera just to evade the limit.
   If exhausted, you may adapt the proxy's unseen completion to the image ONLY outside the GT's
   visible region. Never change GT-visible geometry, camera or alignment to fit a reference.
   Save before/after GT renders and camera/measurement evidence proving that this fallback left
   the GT-visible region unchanged. Occluding geometry outside that region is also forbidden.
   If still unsuitable, set `generate: false` and `notes.references.<id>.verdict: discarded`, with
   a reason. The image and its receipts remain in history but it is excluded from delivery;
   other accepted references remain available. Recheck the scene against retained references.
5. **Peer review.** If enabled, set the notes verdict to PASS when the scene is ready
   and run `./wb review` directly. It already checks the scene, freezes a snapshot and requests a separate
   visual review. Moving actors also require motion samples. Retrieve findings with
   `./wb review --wait`. Each BUILD may request one review, with at most three per build
   including technical failures. For a technical failure, save REWORK with the reason.
   Answer every finding in `notes.json.review` with the fix or evidence for leaving it unchanged.
6. Run `./wb check` after saving review answers. On PASS with the required visual evidence,
   deliver. Only recheck after a relevant change.

## Efficient iteration

- Establish the camera, ground and scale before detailing the scene. Trace related items
  together from zooms and check the overlay. Render a complete first pass, including the
  ground beyond the visible frame. Use simple repeated shapes where appropriate.
- Use one `./wb align` for a group of edits. It refreshes measurement and includes the
  colour summary. Use `./wb compare` for the affected regions and `./wb colour` for
  individual material issues. Reuse evidence for unchanged areas.
- Prioritize wrong camera geometry, missing objects, occlusions and visible differences.
  When the same finding persists, inspect its cause before further edits. Keep an accurate
  result with documented evidence where the acceptance rules permit it.
- On a returned build, start with the new findings. Keep verified work and restrict
  changes to the affected geometry or assets. Use `analysis/WORKLOG.md` for short
  handoff notes when needed. After compaction resume from the saved decisions.
{pictures}

{feedback}

## The scene

{style}
