# Wan 2.2: writing a clip

## How a video is made
- One clip (up to 5 s): `wan22.image_to_video` with the image's `generation_id` and
  a prompt. Show it before going on.
- Longer than one clip: a scene, `plan_scene` with `seconds`, `start` and `beats`.
- "Go on" on a clip already made: `wan22.extend_svi` (else `wan22.extend`) on the
  newest result; it returns the whole video.

Leave `resolution` and `motion` out unless the person said them: the server makes a
draft (480, natural pace) and says what it made. 720 has more detail and takes about
2.3 times as long. A result "running" is collected with `get_generation`. The same inputs
and seed return the same clip at once. `extend` and `extend_svi` keep the size and
pace of the video they continue.

A clip is always 16 frames a second: Wan was trained that way, and asking it for
more frames only makes it repeat itself. For smoother motion, run
`video.interpolate` at the end (see that guide). To make an approved
draft sharper (upscale 1.5) or smoother (twice the frames): `improve_video`; it
keeps the motion.
Making it again at 720 changes the motion: offer it as `draft` says, and do it when
the person asks.

`extend_svi` holds on to how the first frame looks, so faces and colours keep;
plain `extend` drifts warmer after two or three. Where clips meet a quarter second
is shared, so each call adds a little less.

## A loop, or a clip between two images
`wan22.loop` starts and ends on the same image, to play over and over (3 to 5 s).
Ask for motion that comes back by itself: hair or cloth in the wind, breathing,
water, smoke, a sway; a walk away comes out stiff. Its large contact-sheet
frame should look like the image. Make a loop the last step: `extend` breaks it.
If a loop is nearly still, say so and retry with more motion in the prompt.
`wan22.first_last` moves from `image` to `end_image` of the same scene; the prompt
says how one becomes the other. `end` similar ends near it, not on it.

## The prompt
Write in plain English what happens, not what the image looks like: the image
already shows that. One prompt describes one clip.

- What moves, how far and how fast: "she turns her head sharply toward the window",
  "the flag whips in the wind".
- What the camera does, when it matters: "the camera pushes in", "pulls out", "pans
  left", "orbits around her", "follows him from behind", "fixed camera".
- The image sets the light and the style. To change them, change the image. Wan 2.2
  makes no sound: leave speech and music out.
- Keep it to one or two actions. Five seconds is short.
- No "slowly" or "slow" unless the person wants slow motion: in a test they
  cut the clip's motion about in half.

For `extend`, describe only the next few seconds, continuing from where the last
clip ended, at its pace. It keeps the LoRAs and the recipe values of the clip it
continues; pass `loras: []` to go on without them.

## The values of the recipe
Leave `steps`, `shift`, `cfg` and `nag` alone. When the person asks to change one, comments on
a result the prompt cannot fix, or wants
something kept out of the clip that the prompt did not keep out, read
[recipe](references/recipe.md) first.
