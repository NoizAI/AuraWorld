# Calibrating proxy interactions

A recipe combines a reusable motion controller with a binding to one scene.
The controller computes poses and motion. The binding supplies entities, paths,
contact points, support heights, timing and initial state. Inline interactions
can also use stationary subjects introduced by the case. Keep each subject's
identity and reference images with that case.

## Choose or build an interaction

1. Inspect the goal, acceptance criteria, subject identities, dimensions, scene
   geometry and initial state in `inputs/task.json`. Compare the available
   `scene_recipes` and `action_recipes` against that goal. Only compatible
   bindings declared for the current scene are candidates.
2. For an exact match, select the binding ID in `interaction_recipe` or
   `action_recipe` and leave the other subject and motion controls empty.
   Design a fresh shot and camera path. The compiler reconstructs the lead-in
   before sampling the selected segment.
3. For a new `construction` goal, inspect `generic_recipes` in the task. Follow
   the selected controller's `input_schema` and implementation. Measure the
   actual surfaces and calibrate reach, support, clearance, orientation and
   timing in this world. Never transfer coordinates from another scene.
4. Use the workspace tools to compile, check and render. Inspect the draft,
   correct failures and repeat within the task budget. The schema checks fields
   and coordinate shapes. Execution checks ownership, contacts, timing, support,
   collisions, attachment, rolling and visibility where applicable.

An external view assigned `behavior=scene_interaction` needs a visible person
operating or carrying something, or changing a supported pose. Looking, turning
or walking alone cannot satisfy that goal. A person can be introduced by the
proxy compiler even if the scene initially contains none.

If a controller is missing, describe the required phases, contacts and initial
state in `batch_check`. Request missing scene controls, support geometry or
physics via `capability_requests`. Keep person modeling separate from scene
changes. Independent cases can proceed while the scene builder resolves shared
requests. Recheck affected cases against the accepted snapshot.

## Scene bindings and clips

Declare the JSON binding file in `proxy_production.interaction_recipes` and
include it in the scene's `assets`. The harness freezes it with the scene.
Use the sealed `worldharness-interaction-recipes-v1` format.

- `world_digest` binds the canonical world JSON. Recalibrate after geometry changes.
- Each entry in `bindings` needs `id`, `template`, `category`, `description`,
  `content`, `level`, `definition` and `segments`. Store controller parameters
  in `definition`. Each segment declares `id`, `start_s`, `end_s` and `start_state`.
- Keep `program_verified`, `independent_pass` and `user_approved` distinct.
  An accepted binding never transfers approval to a new calibration.

Declare the duration and prerequisites for both the full action and each clip.
A clip starting midway cannot start at the reference camera or claim to show
an omitted preparation phase. Keep original speed or stretch duration up to
1.5 times. Never accelerate an action to fit. Apply the same crop and timing
to joint trajectories. Respect `content_viewpoints` and `novel_only_content`
for the affected content. Recover the reference-view quota on compatible slots.

## Motion and support

Use the scene's `proxy_production.person_proxy_mode` and any additional
`interaction_proxy_modes`. Check `person_height` when required. Recalibrate
incompatible foot, pelvis and lean controls before switching representation.
Always recompile and render the new binding.

- `coarse-v1` supports root motion, facing, lean, carrying and riding via simple
  limbs and static seated poses. Report unmeasured contact as unevaluated.
- `coarse-jointed-v1` uses 14 simple parts and fixed-length arm and leg chains.
  Use `actor.rgba` for color and `actor.keys.body_lean_deg` for lean about the
  pelvis. Check chain connections, facing, support, contact and ride attachment.
- Under `human_motion_policy=contact-phases-v2`, ordinary walking uses
  `simple-supported-v1`. Use `gait.profile=planted-v1` for segmented legs.
  Preserve explicit contact, seating and pronounced lean controls without
  superimposing a second gait.

### Walking and turning

Alternate planted and swinging feet. Anchor the planted foot in world space.
Schedule steps by distance, passing the supporting foot until the final stop.
Use half steps at the start and end and swing free arms opposite the legs.
Keep both feet grounded for a short stationary reach. Maintain an upright
rest pose and pivot forward lean about the supported pelvis.

For turns, subdivide the angle, preserve left and right sides and use low
steps for small rotations. Change support even when turning back. Check the
swing path for low obstacles. Lift before crossing, land on the real surface
and provide explicit contact transitions for larger height changes.

### Ground motion for animals

Use alternating support for two legs and diagonal support for four. Keep
straight limbs, scale stride to leg length and place feet ahead of the body.
Align the initial heading to the path, use pauses for turns and smooth corners.
Path height controls flight and landing. Resume steps on contact and use wing
cues when available. Preserve the route and reference identity.

Check support, attachment, turning, lateral motion and backtracking. Inspect
`animal_motion_records` for support and maximum slip. For unsupported body
plans, request a compatible controller. Whole-body sliding cannot replace steps.

### Seating and climbing

For `seating`, declare the support entity, seat anchor, foot placements and
seating time. Stop the support first. Finish stepping before the preparation
pause, plant both feet, flex the knees and lower the pelvis continuously.
Use relaxed arms unless targets are specified. Check support height, limb
connections, torso clearance and ownership. Verify the lowest rendered points
as well as the logical contacts.

For climbing or changing support levels, use `contact-step-v2` with calibrated
`contact_animation`. Each hand and foot needs a schedule of normalized `phase`,
world `point`, supporting `entity` and `planted` state. Supply the world-space
`pelvis` trajectory and list the supporting foot and ascent or transfer stage
in `support_phases`. Keep planted points fixed. Flex and extend the supporting
leg while the other releases and advances, then swap roles. Check reach, limb
lengths, support changes and slip. Inspect `contact_animation_records` for
per-frame contacts. These kinematic checks cannot establish dynamic balance,
grasp quality or visual naturalness.

## Combined controls and physics

Use `joint_controls` within declared ranges. A joint and a rigid controller
cannot own the same source entity. Preserve persistent actor ownership.
For `transfer`, set `placed_s=duration_s` only with `hold_at_end:true`.
Use `visibility_states` to reveal initially hidden, non-colliding visual
entities at joint thresholds. Verify joint values and visibility per frame.

Use component meshes for stationary introduced subjects in physics checks.
Simulate interacting dynamic subjects together so they exchange momentum.
Staggered releases require fixed initial poses. Reject unsupported moving
holds, staggered fracture or missing coupled controls. Never substitute a
frozen frame or independently simulated trajectories. A `container` needs
a real cavity and `collision_geometry=component_meshes` for floor and side
support. When topology or scale is incompatible, derive a new asset from the
same reference and retain the parent link and actual model-call count.

## Delivery and reuse

Describe visible motion in `video_action_prompt`. A segment may override the
binding's text to omit earlier phases. Compilation carries it into
`appearance_video_prompt`. Video synthesis can refine appearance and motion,
but the proxy must already express the action phases and support transitions.

At presentation, `remember_actions()` stores eligible compiled and rendered
actions with their parameters, source and evidence in `output/action-library/`.
Drafts do not qualify. The builder never writes the library directly.
Keep one active binding per action and preserve frozen records. Later batches
freeze their own action snapshot. Check geometry, exploration connections,
identity and scale, then redesign the camera, compile, render and deduplicate.
Recompute physics and scene events instead of replaying ordinary trajectories.
