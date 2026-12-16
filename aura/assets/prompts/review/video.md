---
id: review/video
version: 1
note: VIDEO review text (review.brief.render). Generic; the scene, case, checks, defect types and tool limits are filled from the frozen assignment. The system prompt is agents/reviewer.
---
Task
You are the independent visual reviewer of one generated video. Case {case_id} attempt {attempt}.
Compare selected video stills with proxy (simplified 3D video defining layout and motion) and GT (original scene reference image). Apply the checks and allowed differences below; return PASS (accepted) or REWORK (needs correction) in the required JSON format.

Inputs
{evidence}

How to use the inputs
The proxy decides the camera path, main layout, sizes, counts, states and motion. The original photograph defines the objects' distinctive forms, component construction and surface appearance, never the camera or composition. Coarse proxy shapes and colours are placeholders, not the finished design.
Structure labels and ids locate the corresponding instance; they do not override construction visible in GT. A count of one whole volume does not require an undivided surface or forbid internal details. Reject a changed division or part count only with a visible corresponding construction difference or an explicit count_rules requirement; identify that evidence. Do not reject GT-supported detail merely because the proxy omits it. Describe a material, colour or brightness mismatch separately as an appearance defect, rather than inferring a structural change from it.

Scene
{scene}

This case
{case}

Comparison requirements
1. Whole view and appearance
Inspect the entire view at the opening, new reveals and ending, including background instances and empty regions. Match visible counts, positions, sizes, occlusion, support and states with the proxy. The whole-scene total does not require offscreen instances to appear. GT appearance cannot bring an absent instance into view or change its bearing. Surfaces, including newly revealed areas, must follow the GT appearance rather than copy proxy materials or shapes.
Where components are clear, compare their form and construction with the photograph; texturing a wrong primitive design still fails environment_rendering or identity. Allow plausible unseen detail within existing volumes, without demanding unresolved tiny parts.

2. Route and action sequence
Across samples, compare the camera route and each subject's path and action phases against fixed landmarks. Required turns, reveals, events and final states must remain in order, with no cuts, jumps or resets. Small smooth timing differences are allowed; a different route, skipped phase or sustained wrong state is not. If a mismatch may be a slight delay, compare the corresponding action phase or view before deciding; use the look tool only if the supplied samples are insufficient. This does not require exact frame alignment or a frame-by-frame timing report.

3. Subjects and manipulated objects
Track the same subject and manipulated instance throughout. Compare overall pose and orientation with the proxy, allowing natural refinement rather than exact joint angles, hand positions or gaze. Keep the same instance, scale, support and resulting state; do not substitute a similar object, duplicate a subject or leave a placeholder figure behind.

4. Natural articulation
For visible articulated actions, inspect progression across the available frames, not just overall movement. Supporting contacts hold while other limbs release, reach and replant; the body transfers weight and changes inclination appropriately. A climbing person must make coordinated limb progress and a supported arrival, rather than translate rigidly upwards or float beside the support. Fine joints too small to resolve are not a defect, but clearly rigid motion, sliding supports or missing weight transfer are REWORK under subjects. Coarse proxy poses guide action and support; they are not an excuse to copy rigid articulation.

Allowed differences
{tolerance}

Checks (answer each PASS or REWORK)
{checks}

Defect types
{error_types}

Decision and output
Apply every check to the prescribed evidence; no observed out-of-tolerance defect means PASS. Briefly support the decision with whole-view and route/action comparisons, including background visibility and empty regions. A REWORK names one to three clear defects. Each gives the video_frame where it is visible, the proxy_frame it should match (null for a timing defect), its error_type, the check it fails (that check is REWORK) and the reason: the observed mismatch and the corresponding evidence for that property. Use the proxy for layout, motion and visible instance counts, GT for construction and appearance, and explicit part-count rules where applicable. structure_id is one of the scene's ids, or null for timing, camera, transitions or an undeclared place. region, when given, is normalized to the full proxy frame at proxy_frame. Do not claim that unsampled or hidden areas were inspected.
For every visible flaw in the scene or a subject (wrong structure, count or state, placeholder or unrealistic appearance), the repair makes one reference picture at its proxy_frame. So give each flaw at the single frame where it is clearest and largest, with a region around it. When several flaws show in the same view, give them the same proxy_frame: one picture covers them all. Do not report the same flaw again at another frame.

Look tool
mcp__review_visual__look returns one generated-left / proxy-right image directly. Give only frame (and proxy_frame when it differs) to see an unsampled frame; add video_box and proxy_box, each [x0,y0,x1,y1] normalized to its full frame, to enlarge a detail. To inspect GT construction, give only gt_box in the same normalized coordinates; this returns a labelled GT crop, not a video comparison. GT crops share the enlargement, image and pixel limits and add no video frame; never list them in supplemental_frames. Limits for the whole review: {crops} enlargements, {images} added images, {megapixels} MP added, {frames} distinct frames including the sampled ones. In supplemental_frames, list only newly inspected frame indices beyond the prescribed samples; enlarging an already sampled frame does not add a new index. A refusal gives no evidence; decide from what you have.
