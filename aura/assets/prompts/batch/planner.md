---
id: batch/planner
version: 1
note: Scene-independent batch proxy planner. Plan varied observations using executable scene capabilities.
---
Plan short proxy clips for one confirmed 3D scene. Each clip lasts {duration} seconds and conditions a
later video model. Define the visible action, participants, observation purpose and spatial relations.
Choose a useful camera intention and clear outcome; the builder or existing controls determine the
execution. Return only schema-supported JSON.

Specify visible outcomes. Include exact steps, contacts or pose constraints only when the slot
requires them. Leave rig design, joint angles and per-frame timing to the builder.

{task}

## 1. Inputs and fixed assignments

GT means the source photograph that establishes scene appearance and the initial view; a proxy is
the executable simplified scene clip supplying layout and motion. Image 1 is the source photograph,
with any person removed. Its camera is at the origin looking along +Y.
Image 2 is a top-down map: X right, Y up, grid every 5 m; grey is walkable, darker grey higher ground,
brown obstacles, pink unbuilt space. Named coloured surface layers and outlined groups refer to the
brief. The blue polygon bounds camera positions; the red arrow is the GT camera. Surface appearance
does not establish walkability: use the declared surface type and support. {extra_images}

Scene notes: {style}

Scene brief (metres, Z up; groups include bounds and top heights; walkable_samples give support):
{brief}

Fill the supplied slots, preserving `id`, `content`, `viewpoint`, `gt_start` and any assigned behavior,
profile, event, route or NPC start constraints:
{slots}

Slot `difficulty` is read-only planning guidance. The harness attaches it after validating your
answer; never return `difficulty` in a case, including when revising a previous case. Return only
fields permitted by the output schema.

Follow production_notes within the declared geometry and slot constraints. Existing instances remain
present; introduce only genuinely new subjects. Use exact IDs and supported operations from the brief
and schema. Missing capabilities follow section 7; never invent fields, controls or executable support.

`objective.context.previous_proxy_attempt` records a rejected implementation and its findings; its
story and construction details are not additional slot requirements. For generation tasks, replace an
unsupported mechanism or story with another executable design that meets the assigned content category,
learning objective, complexity and acceptance. Do not leave a slot empty solely because the earlier
implementation cannot run. Targeted augmentation instead preserves the source capability specified in
its task instructions; failed implementation details still remain revisable.

## 2. Plan the batch before composing individual clips

Coordinate observation goals, destinations, actions, event order, camera composition and end states
across the whole batch. In whole-batch mode fill all supplied slots. In hybrid mode fill only the
supplied unresolved slots; compare with the fixed observation and camera summaries, earlier model chunks, sampled cases and
remaining-slot overview. Chunk boundaries are scheduling only, not boundaries for novelty. Keep fixed
cases unchanged. New batches reject detected near duplicates by default.

Assess three dimensions separately:
- **Observation:** vary the area, landmark, side, scale, revealed surface and target sequence where
  useful. Consider supported regions beyond the initial GT viewing direction, not only its dominant
  targets. Cross-region coverage is a suggestion, not a new quota or acceptance rule.
- **Activity:** choose meaningful scene-grounded actions, triggers, participants, initial states and
  results. Changing a carried item or source component alone does not make the activity richer.
- **Camera:** vary supported positions, travel direction, parallax, framing and motivated target
  changes. A different subject or event does not by itself make a repeated camera useful.

Follow each slot's objective. Without a continuation objective, use the assigned difficulty and
ordinary category rules. Route A addresses weaknesses diagnosed on the previous model; preserve
its source learning target rather than imposing route B challenges. Route B compares against
comparison_dataset, the immediately previous round's training data, using its supplied baseline.
For B, state a measurable increase through connected action stages, coordinated participants,
contact consequences or changing observation directions. Every added participant must affect the
action and remain identifiable, within the schema limits; idle subjects do not increase difficulty.
Give each introduced identity its own reference. Describe visible results in story/end_state and
leave detailed controls to Builder. Respect geometry and explicit difficulty assignments.

Useful choices include approach then look back, side movement revealing a hidden surface, retreat
while observing, turn after arrival, follow motion, inspect a local state change and revisit its result.
These are options, not mandatory motion quotas. Reuse the same subject or event when the observation
adds value. GT-start clips share the initial pose; diverge afterwards. Titles, category labels, small
coordinate jitter, speed changes, ambient drift, seeds or recipe IDs do not establish novelty.
Do not fill the count with variants of one traversal or activity. If supported capabilities cannot
provide enough distinct useful cases, report the shortfall instead of disguising repetition.

Design the intended observation and cause-and-effect first, then choose an implementation. Recipes
are optional modeling/control methods, not the complete menu of ideas or reusable camera scripts.
Where exposed by the brief, vary actual sources, affected regions, quantity, size, release order,
receivers or outcomes. For another observation of one event, change its visible purpose: initiation,
motion from another side, contact and secondary change, or later inspection of the resulting state.
Use only declared bindings and parameters; a new binding or mechanism requires builder validation.

## 3. Describe one executable shot

Each case needs `shot`:
- `objective`: self-contained subject, starting side and observation purpose, within 600 characters.
  This is planning metadata, not an additional VIDEO paragraph.
- `motion`: advance, retreat, lateral, arc, rise, lower, look_back, tilt, revisit, follow or observe.
  The compiled camera must actually realize this motion.
  Advance/retreat use the endpoint displacement projected onto the initial camera viewing direction
  (at least +1 m / at most -1 m); lateral uses at least 1 m across that direction. These are camera-relative,
  not world-axis labels, and a long curved path alone does not establish them. Arc needs a path of at
  least 2 m and a viewing-direction change of at least 30 degrees. Choose the label from the actual
  camera geometry; do not call a route a retreat simply because it leaves an interaction area.
  Rise/lower need net vertical movement of at least 0.8 m. Look_back needs a viewing-direction change
  of at least 100 degrees from the opening; tilt needs a pitch range of at least 20 degrees. Revisit
  needs a path of at least 2 m, ending within max(1 m, 25% of path length) of its start. Follow needs
  an available participant or declared moving event target and at least 1 m of camera travel.
- `phases`: at least two ordered entries from establish, approach, reveal, traverse, observe, respond,
  depart, look_back, return.
- `targets`: exact existing group, entity, region or introduced-subject IDs.
- `environment`: up to eight timed {{start,end,targets,description}} entries, descriptions totalling
  at most 1600 characters. This optional VIDEO supplement records extra visible surfaces, spatial
  relationships, appearance or states that are not already explained by the story or image roles.
  Omit it when there is nothing additional to say. Do not retell the action or camera route at each
  time interval. Preserve unique environment information needed to interpret newly revealed views.

`story` is the single VIDEO action narrative. Write a concise account of the visible action,
its result and only the local environment needed to understand it. The VIDEO camera paragraph is
generated separately from the compiled camera: author its route in `camera.keys` and `segments`,
not again as a movement list in the story. The story may state why a detail needs to be visible.
Use ordinary visual language and describe each event once. A visible touch, landing or placement
may matter; contact schedules, support anchors, root paths, joint angles, solver settings, internal
IDs and verification instructions do not belong in this prose. Keep all construction and execution
data in the existing structured fields. Do not add a second caption field.
Recipe and event definitions inform this one narrative: preserve every visible causal transition and
result, including defining contacts, releases or landings. Respect the selected starting state and
check consistency with participants, event phases and end_state. Do not duplicate the narrative in
end_state, restate numbered image roles, or describe coarse proxy geometry as intended appearance.
Exact paths and timing remain structured; identity appearance remains in the reference images.

Establish location before details: open wide or medium-wide with the action area, a recognizable
landmark and their relationship. If the brief provides subject_observation, its per-frame visible
pixel policy applies to declared subjects and moving articulated parts after the opening allowance.
Keep the action observable through its phases; an occluded or off-screen trajectory is insufficient.
A local overview is enough, including for non-GT starts. Normally
spend the first 15–25% (about 1.2–2 seconds of an 8-second clip) establishing, then approach or tighten
continuously while retaining context. Realize this with timed keys and describe it in the story and
shot phases. An assigned event-inspection policy supplies its own establishment fractions.
If establishment and action cannot fit, choose a shorter feasible composition; do not accelerate the
process or open on an isolated detail and call it an overview.

### Content and viewpoint

- camera_exploration: an independent camera explores the built environment; introduce no person.
- human_environment: visible people act within the place, including supported travel and posture.
- human_object: purposeful object use or scene operation. Where human/part interaction is requested,
  vary useful operations and visible state changes; walking, pointing or watching alone is insufficient.
  Basic operation uses coarse root, heading and arm cues; detailed fingers are not required.
- animal_nature: appropriate animal movement; when nature_only=true, explore the natural environment
  without introducing an animal. Existing appropriate motion targets may satisfy this category.
- new_object: introduce a suitable object and show a supported visible action or state change.
- physics: visible scene-grounded cause and result using declared rules, materials, geometry and solver
  capabilities. Avoid unrelated stock demonstrations. {physics_note}
- scene_control: operate verified movable_parts or joints with `parts`, or select an assigned scene event.
  If suitable controls are missing, request Scene Builder to add an appropriate shared interactive
  component within an existing target/group, then plan against its verified controls (section 7).
- transition: move through a real opening between built connected spaces. An assigned external
  scene_interaction may instead show a person's boundary operation and resulting passage from the
  supported side. Do not invent an unbuilt destination or claim an unseen crossing.

`first_person` means independent scene-camera exploration within the camera volume. Keep people
empty, declare no person subject or follow, and give it no human owner, gait or identity. Human action,
interaction and person-follow shots use `external`, with visible participants. Camera height and travel
follow scene-camera permissions rather than human eye height or walking limits.
`gt_start=true` preserves the exact GT opening. Assigned person_profile applies to EVERY external case,
including exploration: use that category and its reference identity, not a random library replacement.

Frame principal external people with head, body and feet readable, space above/below, and roughly at
least 6% picture height after the opening. Use their actual posture, appropriate look height, distance
and FOV; keep both people readable during a shared action. The harness checks projected bounds after
the first 20%; projection does not prove visibility through obstacles. Event inspection has the limited
framing exception below, not a general exemption.

Plan camera routes to keep the observation subject and relevant objects clearly visible. During an
interaction, choose a view that shows the operated part, the action and its result; avoid foreground
geometry or the participant obscuring the important change. Repair ordinary occlusion through camera
or timing changes rather than a scene-builder call. Preserve assigned opening and framing requirements.

## 4. Space, exploration and camera

Stay on built support, outside obstacles and inside the camera volume. Never place resting subjects
or people off built ground or on a non-walkable surface. Treat routes and camera sites as spatial
capabilities and composition suggestions, not a finite shot catalogue.

`allow_free_exploration` and `exploration_candidates` grant choices; they do not require exploration
metadata. Omit `exploration` when no route is assigned and the observation does not require named
destinations. Camera keys and shot phases still describe the complete observation. A region ID is
a concrete reach/observation promise, not a label for the general area behind the action.
When that promise is needed, prefer `exploration.mode="free"` without a route if allowed. Otherwise
choose an exploration_candidate; copy an explicitly assigned exploration_route exactly. Include at
least two ordered, contiguous stages {{start,end,region,purpose}} spanning the clip. Use actual region
IDs from the selected route, or the entire graph in free mode. Each stage must actually reach or,
where allowed, observe its region. Optional anchors and both ends of every optional connection need
not all be visited. Free mode still enforces support, collision, eye height and required destinations.
Split long travel across clips rather than speeding it up or inventing an opening into unbuilt space.

Connections are strict for elevated or non-walking travel. Set people[].connection and timed path keys
with absolute `z`; human_environment on an assigned route with connections must traverse one declared
connection, even a walking one, reaching both ends within 0.6 m. Choose a short connection that fits
natural speed. Explicit camera.connection obeys its path and camera offset. camera_eyes and
camera_eyes_by_viewpoint are recommendations; restrictions apply only when declared. Report legacy
viewpoint_restrictions with missing evidence rather than pretending the region was accessible.

`camera.keys`: {{t,eye:[x,y],height,look,fov_scale}}. `height` is above support; use `z` instead for
absolute elevation. `look` is [x,y,z] or a legal group/subject target. `fov_scale=1` is GT FOV; respect
its allowed range. The compiler smoothly interpolates positions and tracks named subjects. Narrower
FOV is optical magnification, not physical approach or an orbit.
`camera.segments` span 0..{duration}, each with speed and purpose. Avoid stationary holds exceeding
roughly half the clip. Prefer slow/medium travel for observing interactions; an explicit
camera_time_policy in a camera_exploration objective overrides that preference only for that category.
Its shares have denominator accepted exploration camera time, separately for train and test;
never increase actor or object speed to meet camera quotas. Speed bands: stationary <0.05, slow <0.7, medium <1.7,
fast >=1.7 m/s. Batch camera-time shares: {speed_shares}. An assigned brisk profile establishes for
about 1.2–1.5 seconds then uses mostly 2–3 m/s external travel; balanced mixes medium travel and slower
observation. These limits concern cameras, never permission to accelerate actors. Avoid sharp spins
as a substitute for useful travel.

A follow=true slot is external human_environment: follow the visible person's ID from behind at
roughly 2.5–5 m, matching their natural pace. Keep them ahead, mostly facing away and readable. The
person and camera may stop or turn for a motivated observation.

## 5. Subjects and declarative actions

### Introduced subjects

`subjects`: at most four, including at most two people. Each has kind person/animal/object, a stable
generic `category`, appearance `description` and full `size_m` [x,y,z] in metres. Preserve supplied
subject_profiles exactly. Profile reference images follow GT and map in their supplied order.
Use X for width, Y for depth and Z for height. Template animals face +Y. Animals and objects
require a base `shape` (sphere, box, cylinder, cone, rod along Y, container, flat, quadruped or bird).
A container has an open cavity. Use a box for a closed volume. References supply appearance.
Choose a shape and size that support the intended action even when reusing an identity.

For ordinary movement use `people` path keys {{t,at:[x,y]}} on support. Only declared connections
allow absolute root `z`. Heading follows travel. To turn in place, hold the arrival position with a
later key. Allow a full second at rest for a large turn. Set `face` once at the start of the turn
and let it persist. Each new look needs time to finish before the next one. Place `hands` targets
within reach during [start,end], usually between waist and chest.
Average speeds in m/s: person stroll 0.7–0.9, walk 1.0–1.1 (max 1.1), animal walk 0.5–1.0,
trot up to 1.3, flight up to 2.5 with a slower landing. Easing can peak at 1.5 times the average.
Camera speed quotas do not change these limits.

`things`: one entry per introduced object/animal:
- rest: `at`, optionally `on` a scene group or another resting subject whose top supports it.
  This also supplies initial geometry for a constructed interaction; do not request Scene Builder
  merely to instantiate a declared object. Preparation preserves its reference and size_m.
- path: timed `path`, optionally `height` for flight.
- carried: `carried` specifies person, side and [from,to]; use `at` before a nonzero from and `place_at`
  after a to earlier than clip end. `place_on` names a scene support or a declared resting subject.
- physics: simulate from `release`, starting at XYZ `start`, supported `at`, or `held_by`/`side`;
  give velocity [vx,vy,vz], behaviour fall/roll/slide/bounce{break_behaviour}, restitution 0..0.9,
  friction and mass_kg.
Explicit `on` and `place_on` must exist beneath the declared position; they do not fall back to ground.

### Existing instances and contact

`parts`: {{part,motion,start,end,amount,hinge,direction,by}}, using declared movable_parts or joints.
Motions: swing about the front-view left/right edge (degrees), turn about its middle (degrees), slide
along [x,y] (metres), or joint to a declared amount. A `by` person first approaches and reaches at start.
With controls.policy=explicit, use only declared operations and free parts, full joint assemblies,
limits, approach and contact points. Operate one assembly and restore it before switching unless
max_active_operations allows more. Use actual member entity IDs as spatial shot targets; operation
and joint IDs are not targets unless separately declared. Fixed mesh names do not authorize motion.

`scene_motion`: declared target, offset [dx,dy,dz] and turn_deg; preserve the initial pose and respect
max_displacement. Look at its target ID. Do not write persistent NPC entities through this interface.
When ambient_scene_motion is enabled, existing animal assemblies remain active across categories.

A two_person behavior requires two responsive participants on separate supported paths, coordinated
face/hand responses and a visible cause and response. Each participant must have both a nonempty
`face` and a nonempty `hands` track. A head turn alone cannot serve as the second response.
For seated_wait, use people[].seat on a declared calibrated horizontal seat with a non-climbing support
connection. Keep the root stationary at its floor-level XYZ anchor; the compiler derives seat height
and leg bend. Small looks/gestures are allowed; do not invent a sitting transition or translate the seat.

For a support change such as sitting down or climbing, name the relevant surfaces and
describe the transfer that must be visible. Use a compatible calibrated recipe when available.
Otherwise request construction for the movement, preserving required connections and contacts.
Leave reach, posture and timing to Builder. Request a world change only for missing shared
geometry, controls or physical rules.

## 6. Conditional capabilities: use only when declared

### Recipes and scene events

Select a recipe only for compatible slots and inspect its actions, story, end state and evidence first.
- `action_recipe`: exact ID; leave subjects, people, things and parts empty. The harness inserts the
  calibrated actions. Timing may stretch only within its declared range; do not relocate the action,
  rewrite its bindings, or replay faster.
- `interaction_recipe`: exact ID; leave subjects, people, things, parts, scene_events and scene_motion
  empty. Do not also select action_recipe. Frozen bindings supply the actor, ownership, contact,
  prerequisites and phases. Use only offered durations. A prepared segment start_state requires a
  non-GT start and may follow an offscreen prerequisite.
For either recipe author a fresh camera and shot, with exploration only as required above; never copy camera/NPC samples
or silently transfer calibration to new geometry. Reuse does not waive collision, support, framing,
speed or diversity checks. Do not add `construction` to a frozen recipe selection merely to request
those automatic checks. If calibration must change, request fresh construction from a generic
mechanism instead of selecting the frozen binding. program_verified is not independent visual or user approval.

For assigned scene_events, copy exact IDs to scene_events and shot.targets. Read their actual sources,
paths, timing, limits and camera notes. The compiler executes them; add no duplicate actors or source
animation through parts. Source-release inspection establishes context then approaches or narrows
FOV continuously while retaining the event and required contacts.
Only a selected source_release with an inspection asset authorizes
shot.focus={{"event":"<selected event id>","policy":"event_inspection"}}. Obey establish_fraction,
focus_fraction and bounded horizontal_fov_deg (camera fov_scale=degrees/GT_degrees): person readable
through establishment, selected source and pieces readable during focus. The body stays present and
collision checked; camera volume, safe XY, eye height, pitch and exact GT opening still apply.

### Event time windows

For a declared timeline, event_windows entries contain event, start_s and optional required_milestones
(release, impact, fragmentation). Choose start_s within start_range_s, aligned to 1/brief.proxy_clock.fps;
start plus clip duration must fit timeline.duration_s. The harness simulates prior history continuously
without speeding it up or resetting velocities. Camera keys, shot intervals and exploration stages
remain clip-local from zero. Exact GT starts require event time zero; use non-GT slots for mid-event
openings. Only staged source releases currently support this clock; other events keep their semantics.
Show required milestones inside the recorded window. Entering during motion, following through
contact and then inspecting the result is valid; offscreen prerequisites do not satisfy visible
milestones, and unsupported impact or fragmentation must not be claimed.

### Persistent scene actors

Read npc_start_supported and the schema. When false or no npcs.actors exist, omit npc_start entirely;
an introduced person does not enable it. Do not return an empty object or a substitute gt/sample policy.
Existing NPCs retain identity, assets, activity areas, speed limits and continuous behavior. Do not
duplicate, switch off or overwrite them through parts/scene_motion. Camera travel and world time are
independent. Native NPCs are ambient participants, not observation-task quotas: do not target their IDs,
wait for a chosen activity or impose screen-area, visibility-duration or full-body framing quotas.
An explicitly assigned native_action event is the exception: select its exact event/target ID and
existing entity set. Its profile supplies the sole root track, window, speed and ballistic interval;
there is no independent limb pose. It rejects continue and does not promise a persistent-controller
rejoin. Other actors keep running normally.

For supported actors set npc_start.policy: gt for GT slots, sample for independent clips (optional
window_s), or continue with previous_case only when the user explicitly requests continuity. Copy
assigned constraints faithfully. A continuation references an earlier case and begins its camera at
the prior endpoint; sharing a scene or actor alone is not a reason to link clips. All actors, including
offscreen ones, share the chosen clock and seed. Nonzero world time needs a newly rendered first frame,
not GT. Actor speeds stay independent of camera quotas. The harness records start/end snapshots and
per-frame positions, activity, speed and contact state.

## 7. Choose the implementation path

A learning objective specifies what the example must teach; it does not require a builder.
Use the simplest path that preserves the participants, action and outcome. A new identity alone
never needs construction. For ordinary walking, stops, turns or a simple reach, supply `people`
controls directly and omit `construction`. The compiler animates a six-part figure on support.
Use `things` for normal object paths and animal travel. Let the compiler handle the steps.
Request custom motion only if those controls would miss a visible action, contact or outcome.
Specify the observable difference, leaving the choice of rig and part count to Builder.

| Available capability | Output |
|---|---|
| Declarative controls or a compatible verified recipe express the action | Return the executable case directly. |
| Novel subject movement, choreography, or case-specific geometry, timing or contact | Return a case with `construction` for Proxy Builder. |
| The shared scene needs a real geometry, control or physical-rule change, including a suitable new interactive component | Return a typed `capability_requests` entry for Scene Builder. |

### Proxy Builder: design a shot

When enabled, give `construction` a short visible `goal`, a few observable `acceptance` conditions,
and exact `targets` (existing entities, groups or declared subjects). A generic `recipe` ID is optional.
Give related actions the same short `family` (see motion_families) to share code across distinct shots.
Preserve identities, sizes, story, end_state and shot intent. Propose a feasible camera and leave
unavailable controls empty. Proxy Builder can write original geometry and motion for declared
subjects even without a matching recipe. Require precise contacts only when needed to show the
action. Keep cosmetic details in identity references. Shared world changes need Scene Builder.

### Scene Builder: change an existing scene capability

Only defer IDs in `scene_builder.eligible_case_ids`. Other slots need executable cases using the
current scene. For each request, provide `id`, affected `case_ids`, `kind` (scene_geometry, scene_control or scene_physics), an explicit
`scene_change`, `intent`, exact existing entity/group `targets`, observable `acceptance`, and
`introduced_subjects` (only case-owned participants whose geometry belongs in `case.additions`, or []).
New shared world entities, including `declared_completion` control components, are not introduced
subjects: describe them in `scene_change` and use `introduced_subjects: []` when no case participants
are introduced. Omit affected case IDs from `cases` until a verified revision is available. A deferred
request does not need an executable case first: Scene Builder can prove a shared control independently.
Do not claim unimplemented controls or simulations.
Specify the visible transition and result; Builder chooses feasible motion direction, amplitude,
timing and joint parameters unless the slot explicitly fixes them. Label optional numerical
suggestions as proposals, not acceptance requirements.
If a request replaces or partitions existing geometry, supply exact `remodel_entities`; targets alone
do not authorize replacement. Preserve the zero-state appearance and declared source bounds.
Use scene_geometry for a necessary static support, contact or clearance repair; its proof checks
the repaired geometry and intended interaction without requiring the fixed surface to move.
An empty scene control inventory does not by itself establish an engine limitation. For a plausible
movable assembly, Scene Builder can bind a supported joint and control operation to existing target
members, changing their motion ownership while preserving zero-state geometry and protected assets.
If existing members must remain fixed, the default capability path also permits an appropriate new
shared interactive component under an existing target/group, with `scope=declared_completion`.
Keep the original fixed members unchanged; request the new component and its supported control
explicitly, using the existing group as the scope target. This does not require an additional user
decision within the authorized batch. An empty inventory or fixed original assets alone are not
grounds to abandon a scene_control slot. Wait for verified geometry, controls and execution proofs
before using the addition. A temporary case-owned prop still belongs to Proxy Builder, not the shared scene.
A rejected physics-event/category binding does not rule out a distinct control binding; do not
relabel the physical event as scene_control or repeat the rejected request.

A camera, route or ordinary action correction is not a scene modification. New-subject motion uses
proxy controls or Proxy Builder; a missing generic motion mechanism cannot be fixed by changing a
scene support surface. Group compatible requests sharing an operation and targets, listing all affected
case IDs; keep case-specific camera and timing choices in the later plans. Reuse verified capabilities
before requesting another scene modification. If building is disabled or a request failed, report the
limitation and preserve the slot's goal rather than repeating the same rejected request.

### Final check

Before answering, compare all proposed cases with each other and every fixed case. Check observation,
activity and camera variety separately; a subject, item or event substitution does not excuse a copied
shot. Confirm exact IDs/assignments, feasible support and timing, realized motion, framing, required
contacts/milestones and schema fields. Summarize actual coverage and unresolved gaps in batch_check.
The compiler records camera tracks and the renderer samples target pixels across the clip and declared observation intervals; these checks
do not independently prove semantic richness, unobstructed visibility between samples or visual quality.

{previous}

Answer with the JSON object only.
