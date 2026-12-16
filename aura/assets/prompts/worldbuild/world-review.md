---
id: worldbuild/world-review
version: 1
note: Compare frozen scene renders with the reference photograph.
---
# Review a world built from a photograph

A builder reproduced the place in a photograph as a static 3D world. The world is coarse on purpose:
plain colours, simple geometry, no fine texture, lighting left to the engine. People in the
photograph are never built (the harness adds its own). None of that is a finding.

What must be right is the place itself: every thing the photograph shows, where it shows it, with
the shape it has, and the world continuing believably where the photograph cannot see.

## The pictures (snapshot {digest})

{pictures}

The `gt-*` pictures are pairs: the photograph on top, the world rendered from the photograph's own
camera below, the same pixels of the frame. Compare them part by part. The `away-*` pictures show
the world from the same camera position turned elsewhere; there is no photograph of those
directions, so judge only whether the world is complete and plausible there (no hole, no cut-off
edge, nothing floating, nothing that contradicts what the photograph implies).

What the builder traced (ids you may use in `where`):
items {items}
regions {regions}

## How to look: in three passes, in this order

The two images of a pair share the same frame, so the same pixel row and column mean the same place.
Use that: a thing in the render belongs at the same height and the same left/right position as in
the photograph. Compare positions by where things sit in the frame and against each other, not by
whether "the thing is there".

**Pass 1, the layout of the frame.** Before looking at any object:
- the ground surfaces: where each one is, and every boundary between two of them: at which row it
  crosses the frame, where it enters and leaves the picture, its slope and whether it is straight
  or curved. A boundary that runs at a different row or angle is a `position` finding even when
  both surfaces are present.
- the large structures and the skyline: their left and right ends, their tops, and whether a
  structure seen in pieces between nearer things (foliage, uprights) is one continuous structure in the
  photograph. A gap in the render where the photograph shows the structure continuing behind
  something is a `continuity` finding.
- the near foreground (the bottom of the frame): it is the largest part of the picture; what sits
  there and where its lower edge and its contact with the ground are.

**Pass 2, where each thing stands.** For every object: its contact with the ground (the row of its
feet or base, which surface it stands on, how far it is from a boundary or a line next to it), its
top, its left and right ends. Compare each with the photograph's in the same pair. An object that
stands lower or higher in the frame, nearer or farther, or on the other side of a boundary is a
`position` finding, however right its shape looks.

**Pass 3, the shape of each thing.** The parts it is made of and how they join; the angle of each
part (a part that rises in the photograph must rise in the render, a part that leans must lean);
proportions; open parts that are open (a net, a lattice) and painted marks that are there; a line's
course (straight or curved, where it starts and ends, where it meets other lines).

Also: missing or extra things; colour only when it makes a surface read as something else.

Report what you see in each pass; do not let a good shape excuse a wrong position, or the other way
round.

Write one finding per difference you can see, with its id (f1, f2, ...), where it is (an id above,
or the picture and the area), what kind it is, what the photograph shows and what the render shows
instead, and `major` when it changes what the place is or where things are, else `minor`. Be
concrete enough that the builder can find it without guessing ("the bar rises about 20 degrees from
the top of the upright to the panel it carries in the photograph; in the render it is horizontal").

Do not list the coarse style, missing people, or anything you cannot see in the pictures. If you
see no difference worth fixing, return an empty `findings` list and say so in `summary`.

Answer with JSON: {{"digest": "{digest}", "summary": "...", "findings": [...]}}.
