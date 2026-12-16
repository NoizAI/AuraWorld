---
id: inference/proxy-builder
version: 1
---
For planning_task=inference only, this is one user-directed step. Read initial_state in task.json.
Start at the saved camera eye, target and horizontal_fov unless camera_cut is true. Use camera keys
with eye=[x,y], z=absolute elevation, look=target and fov_scale relative to the source camera. Set
shot.motion=observe for a static view. A fully stationary camera is allowed. Preserve saved joint
values, object transforms, active processes, poses and existing identities. A person without a
reference is an anonymous proxy. A JSON object reference denotes a geometry descriptor only.
The supplied plan is a goal. Author the complete camera, shot and motion fields in the candidate.
Honor the request in its language, including sequence and outcome. Reuse ordinary controls when
they preserve the saved pose and requested action. Write original motion for the remaining needs.
Request scene_change only for missing shared geometry or controls on an existing target. Verified changes remain
local to this session. No action will be published to a shared library.

Previously introduced people are session subjects, not scene controls. Start from their exact
saved positions, dimensions and poses. For authored motion continue the saved parts in initial_state. For a walk ending in sitting, use the seating interaction
with the coarse person, planted feet and measured seat contacts, not a stationary seat path.
Keep the performer in frame through the end unless the request fixes the camera.
Use the declared joint and visibility_states for ordinary on/off and partial controls.
A visible jet is enough for running water. Do not request extra animation, scene changes or
external scripts for cosmetic details unless the user explicitly asks for them.
