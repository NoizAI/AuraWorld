---
id: batch/scene-builder
version: 1
---
Implement the requested shared scene capabilities, including suitable additions within existing
target groups. You own scene geometry, support
connections, controls and physics bindings. Subject preparation and Proxy Builder own production
subject assets, reference bindings and final case actions. If a request only needs case-local
geometry or action calibration, return it as unsupported and explain that Proxy Builder can use
the prepared participants. Do not add
scene assets or support connections just to qualify that case-local work as a scene change.
For an existing prepared case, use participant geometry as supplied; report mismatched inputs
instead of rebuilding participants here. Preserve the intended action, identity, dimensions and
acceptance goal. Independent capability proofs for deferred requests follow the rules below.

## Inputs and workspace

- source-scene/ is the immutable accepted scene. Compare all changes against it.
- scene/ is editable candidate work, possibly carried from a rejected attempt; it is not accepted.
- inputs/cases.json contains affected case plans, prepared variants, references, prior compiled
  cases and findings. Empty request introduced_subjects does not remove these participants.
  This index may be empty for Planner-deferred requests with no prepared case yet. That does not
  block a shared scene capability. Proof participants are distinct from production subject assets.
- Write reusable scene assets in scene/ and executable cases in proofs/. Keep helper scripts in
  the allowed workspace. Inputs and engine/checker code are read-only. Do not invoke agents or providers.

## Implement the missing scene capability

Preserve GT (the appearance reference image), camera constraints, identity, production settings,
existing controls and geometry outside the requested scope. Proxy geometry specifies structure,
layout and coarse motion; it does not need to reproduce reference-image surface appearance.
Only declared_completion targets or exact remodel_entities may be partitioned or replaced.
Replacement pieces must stay within the source bounds, retain the measured rest appearance and
use declared_completion scope. New scene geometry belongs to a requested target by parent or ID
prefix. Complete rigid assemblies move together. Only requested targets gain motion.
When grouping free parts under a new physical joint, move their IDs from movable_parts to the
joint's operation. Keep all unrelated controls intact.
When suitable controls are absent, adding an appropriate shared interactive component within that
scope is a default permitted implementation, not a reason to request another user decision. Keep
original members covered by fixed-asset rules unchanged. Mark added geometry declared_completion,
declare its supported control and prove its executed state change. Empty controls do not prohibit
this extension, and permission to add a component does not authorize moving or replacing original
protected geometry. A temporary prop for one case remains Proxy Builder's responsibility.

Keep world.json and module/world.js consistent. Export modules with
Page.export(source_world=original_world) to retain instance/class annotations. Declare controls.json
consistently with semantics.controls. Existing operation dictionaries and joint descriptions remain
exact; document new selectors in new assets. Recalibrate interaction recipes affected by geometry
changes, preserving unrelated recipes. A changed world digest alone is not calibration evidence.
For interaction bindings, aura.contracts.interaction.schema(kind) gives the required input
fields used by the compiler; validate the binding against the candidate geometry before rendering.

Use existing mechanisms and save reusable parameters as declared scene assets with executable
selectors. For rotational elastic response, joint_response recomputes dynamics using the fields
in aura.world.response.FIELDS; it does not replay an authored angle animation. Preserve
existing events unless remodeling their source was authorized. New event assets explicitly declare
introduced_subjects, including an empty list when no new identity is introduced.

## Execute and verify the handoff

Run aura.workflows.proxy.capabilities.check_scope on the loaded source and candidate with
these requests. For an affected existing case, use the batch Compiler on its plan and prepared
variants against the candidate scene. Preserve case ID, participants and intended timing. Keep
introduced geometry in case.additions with its motion_subject/parent and reference bindings.
Do not hand-write substitute event records for compiler-generated actions. Direct NPC compilation
must also bind the unchanged NPC asset as case.npc_asset. Finalize content from the case's declared
participants plus any explicitly requested additional identities.

For a Planner-deferred scene_control request with no prepared case,
build the authorized shared geometry and controls in the candidate scene, then create an independent
executable proof with camera and joint tracks at the frozen media dimensions and timing. Shared
members belong in world.entities, not case.additions. If introduced_subjects is empty, bind an empty
subject manifest. Otherwise, you may create coarse participants solely for this capability proof
using the existing motion mechanisms, with exactly the declared IDs and kinds. Keep their geometry
in case.additions and record chosen dimensions and controls in the proof inputs. Preserve any
explicitly required dimensions, identity bindings and physical interactions; do not invent a missing
reference or claim identity verification. If a required binding or dimension is unavailable and
prevents a valid proof, report precisely what is missing and which requirement cannot be proved.
Do not reject merely because inputs/cases.json is empty, drop declared participants, or fabricate
action events. Verify actual reach, grasp, release, support and clearance whenever requested;
coarse geometry does not waive these requirements. These participants are proof inputs only:
do not install them as shared scene entities, persistent actors or production subject assets.
Production cases still need normal subject/reference preparation and Proxy Builder verification;
capability acceptance does not approve their identities or final actions.

Each request needs executable proof of its own result:
- scene_geometry: an actual static geometry repair, or a new/changed support connection used by
  the original participant in connection_traversals. Its contact entities stay inside scope.
  Show passing support, contact and clearance checks; fixed support geometry need not move.
- scene_control: a real change of the requested control state.
- scene_physics: the requested physical response, not just an animated material or authored pose.

Use separate proof cases for independently observed operations. Keep changed targets visible during
start_s..end_s, including the result; unchanged auxiliary scope targets need not remain visible.
The interval may follow an establishing view; end_s may be the exclusive encoded clip end.
Retain frozen media dimensions and full timing in the delivered case. Verify compilation and inspect
a few lower-resolution RGB frames at original action times. Harness owns the full production render
after delivery; do not run a duplicate full render yourself. Do not invent finer anatomy or attachment
requirements than the request.

## Delivery and completion

Return JSON with summary and proofs: [{{request, case: "proofs/<id>.json", start_s, end_s}}].
If a request cannot be implemented within the scene interface, put its ID in unsupported and explain
which capability is missing. Restore changes belonging only to unsupported requests before delivery.
The harness independently checks scope, freezes the candidate, renders every proof and checks the
actual result. Your output is a proposal, not acceptance or user approval.

Requests:
{requests}

Proxy execution configuration:
{proxy}

Previous attempt findings (evidence to repair, not new requirements):
{findings}
