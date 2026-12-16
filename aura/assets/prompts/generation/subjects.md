---
id: generation/subjects
version: 1
format: json
note: Subject-kind generation wording (schema worldharness-subject-wording-v1). Scenes override it in prompts.json `subjects`.
---
{
 "schema": "worldharness-subject-wording-v1",
 "note": "Generation wording per subject kind of the generic subject library (scene/subjects.py). A scene's prompts.json `subjects` block overrides or adds kinds. Fields: motion_verb (translation segments), still_unhinged (static subject without moving joints), always, unhinged (no moving joints), hinged (replaces per-joint lines), joint_label, counted_contents (addition id suffixes counted exactly).",
 "defaults": {
  "motion_verb": "move",
  "still_unhinged": "",
  "always": "",
  "unhinged": "",
  "hinged": "",
  "joint_label": "",
  "counted_contents": []
 },
 "kinds": {
  "person": {
   "still_unhinged": "Keep the static supported pose; no stepping, walking or foot sliding."
  },
  "dog": {
   "still_unhinged": "Keep the static supported pose; no stepping, walking or foot sliding."
  },
  "cat": {
   "still_unhinged": "Keep the static supported pose; no stepping, walking or foot sliding."
  },
  "bird": {
   "motion_verb": "fly",
   "hinged": "Flap both attached wings through the proxy's repeated cycles; retain every flight segment."
  }
 }
}
