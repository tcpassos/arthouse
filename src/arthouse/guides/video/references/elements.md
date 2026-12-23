# Elements in a scene

For someone or somewhere that comes back in a scene: a character across cuts, a place, a
style.

- **Keep it once** in the elements: `elements`; with "list" when the user names someone,
  to see who is there. `elements_studio` opens the page where the user makes and edits
  them by hand.
- **A character's image** is a square bust portrait on a plain background: make it, show
  it, and add it when the user says it is them.
- **A block after a cut** gets `start_plan` instead of `start`, with the elements as
  `@Name` ("@Mira waits at the bus stop, rain"), and `scene_keyframe` makes those pictures
  from the elements. Write `@` every time.
- **A look that comes back** in several scenes (winter clothes, hair tied up) is a
  variant, `@Mira:winter`. A change for one picture goes only in its text.
- **A place with an image** (the place empty, in the scene's shape) keeps that place and
  that view in every block, on a model that follows places (`scene_keyframe` says "by its
  image"). Another view is a variant with its own image. For a close-up or a framing the
  picture does not show, give the block's `who` the place with `"words": true`: free
  framing, by its words, and the place may vary. On some models a place follows its image
  only in a picture with a character that has one (`scene_keyframe` says so).
- **Things, and places without an image,** come back by their words.
- **A character can have its own model file** (`elements` with `model`, only when the user
  asks): its portraits use it, and so do a scene's pictures when it is the scene's first
  character. One scene uses one file, and the editor lets the user pick another
  character's.
