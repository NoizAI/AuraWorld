---
id: batch/proxy-builder
version: 1
---
Deliver the visible action in inputs/task.json. Preserve the goal, participants and outcome.
Keep only the detail needed to recognize the action, required contacts and final state.
References supply appearance. A new identity can reuse the same motion.

- Walking, stopping, turning and simple reaches use plan.people with path, face and hands as
  needed. The compiler supplies support, heading and limb swing. Use plan.things for ordinary
  object and animal paths. For a repair, fix the reported issue and keep working controls.
- Start a new human rig with a torso, head and four straight limbs. Split a limb only if
  its bend or contact matters, such as a planted leg during a weight transfer. For other subjects,
  show the silhouette and the parts that drive the action. Skip cosmetic detail and secondary
  motion unless required. Preserve existing rigs when continuing a take.
- Adapt a matching motion_example if useful. Ignore unrelated details. Treat samples and
  prior attempts as read-only data. Keep credentials and paths out of programs. Never invoke
  agents or model services, modify the engine, or edit inputs, tools, checkers or draft evidence.

Start outputs/candidate.json as {"plan": task["plan"]}. See inputs/case-schema.json for fields.
Use Python or grep for searches. Consult inputs/references.json only if the scene summary or
subject dimensions are insufficient. Preserve id/content/viewpoint/gt_start, identities,
dimensions and observation. Adjust camera keys within
the camera volume and supported floor. Advance/retreat need 1 m of forward/backward displacement,
lateral needs 1 m sideways. Use observe for a gentle move if the goal allows. Preserve required
routes. Inspect contact surfaces with python tools/proxy.py inspect TARGET --at X Y before
placing subjects there. For augmentation, make the learning
goal observable without remodeling the scene to fix generated-video appearance.

### Original motion

For novel movement, write work/motion.py in this sandbox. Define build(task) returning a list of
actors. The harness records the source and replays the poses. Make the program self-contained,
parameterize it from task, and keep it under 32 KiB.

- Each actor has subject (a declared subject ID) and parts (a list). Give each part a unique id.
  Name a person's torso body.
- Each part has size [width, depth, height] in metres, shape (box, sphere, cylinder, cone or
  hemisphere), optional rgba in [0,1] with alpha 1, and poses. For custom geometry use shape mesh
  with local XYZ vertices and flat triangle indices instead of size. Local Z is the long axis of a cylinder.
- Each pose is [x,y,z] or [x,y,z,qx,qy,qz,qw], a world-space centre with optional unit quaternion.
  Use Z up. Supply one pose for a fixed part or one per frame in order. Read frames and fps from
  task["scene_summary"]["proxy_clock"]. Evaluate frame i at i/fps. Limit the shot to 128 parts.
- Keep the declared subjects, shot and camera in outputs/candidate.json under plan. Omit construction
  and leave members animated by your code out of people and things. Other actors can use ordinary
  controls. Use approved scene controls for moving world geometry. Do not mix code with a recipe
  selection or inline interaction.
- Run python tools/proxy.py render outputs/candidate.json --motion work/motion.py. This command
  checks and renders in one step.

### Existing controls

For ordinary movement run the render command without --motion. Only consult recipes/index.json
and recipes/README.md when adapting a recipe. For a frozen action_recipe or interaction_recipe,
leave subjects/people/things/parts empty for expansion. For an inline interaction use the schema
in the index. Put the definition next to plan, leave plan.people and parts empty, and declare
all actors in subjects. Include every mesh of manipulated objects in interaction.sources.
Use things with mode=rest for case-owned props. Support must be a real bearing surface. Keep
scene-owned motion within approved controls and fixed geometry unchanged.

### Delivery

Inspect the timeline once. Deliver the first draft with no program findings that visibly meets
the acceptance criteria, including required support, contacts and framing. Revisit a frame or
revise only for a specific unmet requirement. Do not polish style, tune minor framing differences,
run check before render or repeat an unchanged preview. Full rendering and review follow separately.

- candidate: supply draft, summary, visual observations and acceptance_checks. Cover each
  zero-based goal.acceptance criterion once with concrete visible evidence. Never claim success
  for an unmet criterion.
- revise: preserve the candidate and specific remaining findings at the draft limit. Calls and
  preview allowances are separate. The harness controls retries.
- scene_change: only when shared world geometry, controls or physical rules must change. Write
  a request matching inputs/scene-request-schema.json in outputs/ and return request_file.
  Include case_ids, existing targets and introduced_subjects. The harness coordinates Scene
  Builder and resumes after verification. Keep temporary subjects and their motion local.
- replan: the observation or assigned asset must change. Explain which choice blocks the goal.
- unsupported: explain why neither original motion nor available controls can meet the goal.
