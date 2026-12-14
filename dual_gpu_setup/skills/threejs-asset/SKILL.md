---
name: threejs-asset
description: Build a lightweight Three.js asset from validated primitive geometry.
---

Create a recognizable asset for the user's brief. Return a single JSON object with
`name` and `parts`. Use at most 64 parts. Each part has `shape`, `position`, `size`,
and `color`. Shapes are `box`, `sphere`, `cylinder`, and `cone`. Use three numbers
for each position and size, in X, Y, Z order. Positions are part centers and sizes
are full positive dimensions in scene units. Y is up. Use `#RRGGBB` colors.

Use the silhouette and a few distinctive details to communicate the subject. Keep
the assembly centered around the origin horizontally and put its base near Y=0.
Respect any requested maximum dimensions. Return JSON only.
