---
id: generation/image-reference
version: 1
note: Reference IMAGE prompt: inputs [target proxy render, original photograph, (subject-only source)]. Names only the target view; the scene inventory and the case route are deliberately absent.
---
Use image 1 as the base frame and render its visible surfaces as one photographic still. Keep its camera position, viewing direction, perspective, framing and crop. This is an appearance transformation of that frame, not a new composition of the scene in image 2.
Image 1 decides the visible objects, their visible counts, relative placement, scale, occlusion, support and state. Preserve occupied and empty regions across the entire picture, including background and edges. Solid surfaces remain solid, openings keep their divisions, and partly clipped or occluded objects remain partial. Add realistic texture, fine contour detail, depth and contact shadows within those existing volumes, without exposing offscreen structures or expanding masses into surrounding free space.
Image 2 defines the same place and existing objects, {scene}: distinctive forms, component construction, smaller parts, materials, colours and lighting. Reconstruct detail abstracted by image 1 from this photograph, rather than merely texturing its primitive shapes. Extend that design plausibly to unseen surfaces within the existing volumes. {subject_source}Only explicitly unmodelled backdrop may be completed without a target counterpart. Keep image 1's canvas aspect ratio; corrections below remain subject to the same view and visible-content constraints.
