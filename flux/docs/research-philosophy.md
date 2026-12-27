# Research philosophy

Imagine a SIGGRAPH talk about FLux in 2030. Skip every claim of being first. What would you show on screen that an artist or renderer developer would want to use today?

Now imagine writing the next rendering textbook. How would you want this problem to be solved? Look for a principle that lets a reader derive the method and adapt it to a problem the book never mentions.

## What makes a question worth pursuing?

Start with a limit on what artists can create or what FLux can compute. Judge the ambition of the work by what removing that limit would change. A large change can justify a risky experiment. A clever solution with little to offer even if it succeeds can wait.

A new capability can be the entire result. Show that it works under the conditions that make it useful. When the promise is better quality or speed, show how much the artist gains under those same conditions.

Prior work can make an ambitious goal affordable. Reproduce the part whose behavior in FLux remains uncertain. When an existing implementation already meets the need, integrate it.

## What makes a solution simple?

Judge simplicity by what stays in production. What must an artist understand to predict the effect of an edit? What state must FLux maintain as a scene changes? How many exceptions must a developer remember to change the implementation safely? Prefer a design whose rules stay the same across scenes and scales.

## When to ask the maintainer

The research lead owns technical decisions within the agreed budget. Ask when a judgment about intended use or appearance would redirect substantial work. Check the original request first. Reviewers who share an assumption about intent can all be wrong.

Show only what the maintainer needs to make that choice. Give a recommendation and say what the answer changes.

## Open questions in rendering

- [GEMS](research/gems.md) asks how a GPU renderer can share shading code across materials that compute their inputs differently.
- [Neural BSDFs](research/neural-bsdf.md) explore how to bake a material's response to light so it can be used under new lighting and from new viewpoints.
- [Neural radiance caching](research/neural-radiance-caching.md) asks when a path tracer can reuse lighting learned from other paths and when it should trace another bounce.
