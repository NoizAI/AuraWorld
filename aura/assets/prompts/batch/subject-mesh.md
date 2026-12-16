---
id: batch/subject-mesh
version: 1
note: Reference-derived mesh recipe for one subject (batch proxy production). Scene-independent.
---
Image 1 is the reference image of one {kind}: {description}. Build its coarse 3D proxy as a parts recipe
in metres so that a coarse render reads as this {kind} at a glance: the right silhouette, proportions and
main colours, with the parts that distinguish it from similar things.

Size: the whole subject must measure {size} (x = width, y = depth front to back, z = height), within 10%.
Frame: origin at the centre of the base footprint, the lowest point at z = 0, +Z up, the front facing +Y.
{pose_note}
Parts: ellipsoid, taperedrod (round rod along local Z with a top radius ratio `taper`), cylinder and box
take `size` [x, y, z] as full extents and `offset` [x, y, z] for their centre; an optional unit quaternion
`quaternion` [x, y, z, w] rotates a part about its centre before the offset. `mesh` takes explicit
`vertices` and triangle `indices` instead (no `size`). Each part has an `id`, a `feature` name (what it
is: "body", "head", "handle", ...) and `rgba` from the reference image's colours (0..1). Use 3 to 30
parts; overlap parts so the subject is one connected piece; no part inside another where it cannot be
seen. Describe what you could not represent in `description`.

Answer with the JSON recipe only: {{"schema": "worldharness-object-recipe-v1", "units": "m",
"description": "...", "parts": [...]}}.
