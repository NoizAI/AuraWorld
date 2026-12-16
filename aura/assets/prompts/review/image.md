---
id: review/image
version: 1
note: IMAGE review text (review.brief.render) of a reference image or a subject concept. Generic; the scene, case and checks are filled from the frozen assignment.
---
Independent review of one generated image. Case {case_id} attempt {attempt}.

Evidence
{evidence}
The target render (a still image of the simplified 3D scene, or proxy) decides visible objects, counts, occupied and empty regions, occlusion, relative size, support and state. The original scene reference image (GT) defines their distinctive forms, component construction and surface appearance, not this view's composition. Where the render abstracts detail, compare the candidate with the photograph: a textured copy of the wrong primitive design fails identity or environment_rendering. Plausible unseen detail must fit the existing volumes and observed design. Labelled subject references define only the named subject's identity and appearance.
Structure labels and ids locate the corresponding instance; they do not override construction visible in GT. A count of one whole volume does not require an undivided surface or forbid internal details. Reject a changed division or part count only with a visible corresponding construction difference or an explicit count_rules requirement; identify that evidence. Do not reject GT-supported detail merely because the proxy omits it. Describe a material, colour or brightness mismatch separately as an appearance defect, rather than inferring a structural change from it.

Scene
{scene}

This case
{case}

Checks (answer each PASS or REWORK)
{checks}

How to compare
Compare the entire candidate with the target render, including the background and edges, even when the repair concerns only one surface. Check both directions: which visible target objects are missing, and which candidate objects have no counterpart in the target? Check readable repeated instances individually; the whole-scene total is not the visible count for this frame. Partly clipped or occluded instances remain partly visible; do not complete them by adding exposed objects elsewhere. For a mass, preserve its bounded extent and support relationships while refining its surface, not the proxy's exact polygons. Only explicitly unmodelled backdrop may be completed freely, and it cannot contradict declared structures or fill a modelled empty region.

Compare each subject's overall pose and orientation with the target. Natural refinement is allowed; exact joint angles, hand positions and facial gaze need not match. Replace every visible placeholder subject one-to-one, without leaving a proxy figure behind. For a manipulated object, match the same instance by its scale, location and surrounding relationships, not colour alone.

Allow modest camera-angle, framing and canvas-aspect differences only when these visible-content constraints remain satisfied. Compare object relationships and proportions, not exact pixels or distance to image borders. Texture, surface grain and soft edge detail may change; added or removed countable objects, new openings, exposed offscreen structures, enlarged occupied regions and changed support are REWORK, even when attractive and consistent with the GT style. A crop that loses the required target or essential context fails. Do not accept a correct repaired surface while overlooking unrelated additions elsewhere.

Deciding
{tolerance}
PASS requires every check to pass. In observations, briefly state the comparison of visible counts, occupied/empty regions and occlusion/support that supports the decision; do not substitute a list of GT-like details for this comparison. For a REWORK, say what is wrong and where, and fail the check it breaks.
If the required output includes repair_instruction, provide a concise positive description of the required corrected image (at most 900 characters), covering every failed check at its location. State the desired result, not the failure narrative; retain the same GT scene and unaffected content. This describes the acceptance requirement, not a generation attempt. Use an empty string for PASS.
