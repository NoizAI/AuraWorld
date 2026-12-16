---
id: generation/subject-model
version: 1
note: Build the subject geometry from its approved concept and measured dimensions.
---
Model one subject as flat-coloured Three.js geometry, from the concept image, so the harness's proxy renderer can draw it where the case puts it.

The subject is `{label}` (kind `{kind}`), standing in {style}. The case describes it as: {description}
{expectations}Its measured target height is {height} scene units. The harness places its support point at scene Z={support}; build the local support at Z=0 and leave global placement to the harness. Meet the declared height to within a few percent; new case subjects use their own target dimensions, not the height of a different subject in the GT.

Use image 1, the approved concept, for the subject's shape, parts, colours and relative scale. Image 2 is the original photograph and guides the scene's appearance. If the images disagree about the subject, follow image 1. Image 3, when present, shows the target proxy view. Use the subject placeholder there to check placement, scale and support. Model the subject's detailed shape from the concept. Use simple distinguishable flat colours and focus on dimensions, part connections, support and clearance.

Deliver `subject.js` exporting `buildSubject(layout)`. It returns a `THREE.Group` of meshes, one mesh per anatomical or structural part, each mesh `name`d with its part name (`head`, `neck`, `leg-front`, `lid`; lowercase, hyphenated). Rules:

- Put the subject at the origin of its own frame: the point that rests on its support is `[0, 0, 0]`, Z is up, +Y is its front. Never place it at a room position: the harness moves it to the case's site and turns it to the case's yaw.
- Build only the subject. Never the floor, the surface it rests on, the room, a shadow plane, a backdrop or a light.
- One mesh per part, a few hundred triangles each at most, no texture, no external file, no canvas, no import except `'./vendor/three.module.js'`. Flat colours only (`MeshStandardMaterial` with one `color`); the renderer supplies its own lighting.
- Deterministic: no `Math.random`, no clock, no `Date`, no async. The same call must build the same geometry every time.
- `layout.subject` repeats the target: `root`, `kind`, `label`, `height`, `position`, `yaw`. Read `height` from it rather than hard-coding a number. Never apply `position` or `yaw` inside buildSubject; the harness applies both once.
- Parts must touch or overlap: a subject of disconnected parts is refused. At least one part must reach the support point, and one part must be its body.

Also report `parts`: every mesh's `name`, its `role` (body, head, neck, limb, tail, appendage, support, carried, other) and what you judged the part and its size from in the concept. In `notes`, say what the concept could not settle and which proportion you chose.
