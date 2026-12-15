# Wan 2.2: writing a clip

## How a video is made
1. Start from an image: one made with `render`, or brought in with `import_image`.
2. Run `wan22.image_to_video` with that image's `generation_id` and a prompt. It
   makes up to 5 seconds.
3. Show the person the clip before going on.
4. For a longer video, run `wan22.extend` on the result, with a prompt for what
   happens next. It returns the whole video. To go on, always pass the newest id.

The clip keeps the image's proportions. A call takes about a minute and a half for
5 seconds: a result that comes back "running" is collected with `get_generation`.
The same inputs with the same seed return the same clip at once.

## Size and frames a second
`resolution` is 480 (the default) or 720. 480 is for trying a prompt; 720 gives the
clip real detail that an upscale later does not have to invent, and takes about
2.3 times as long. For a final clip make it at 720 rather than upscaling a 480 one:
find the prompt at 480, then run it again at 720.

`motion` is fast (the default; clips move a little slowly) or natural (a natural
pace, about 3 times as long). Where the chat shows forms, a call that leaves
`resolution` or `motion` out asks the person first. `extend` and `extend_svi` keep
the size and the `motion` of the video they continue.

A clip is always 16 frames a second: Wan was trained that way, and asking it for
more frames only makes it repeat itself. For smoother motion, run
`video.interpolate` at the end (see that guide). For 1080p, make the clip at
720 and run `video.upscale` with `scale` 1.5.

Each `extend` drifts a little from the first image: colours get warmer and details
change. After two or three, tell the person, and offer to start a new clip from a
fresh image instead.

`wan22.extend_svi` continues a video the same way, but holds on to how its first
frame looks, so many clips in a row keep their faces and colours. Use it for a
video longer than three clips, when `get_guide` lists it as ready. Where the clips
meet a quarter second is shared (look at the contact sheet there), so each call
adds a little less.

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

- What moves and how: "she turns her head toward the window and smiles".
- What the camera does, when it matters: "push in", "the camera pans left",
  "static shot".
- Keep it to one or two actions. Five seconds is short.
- No "slowly" or "slow" unless the person wants slow motion: in a test they
  cut the clip's motion about in half.

For `extend`, describe only the next few seconds, continuing from where the last
clip ended, at its pace. It keeps the LoRAs and the recipe values of the clip it
continues; pass `loras: []` to go on without them.

## The values of the recipe
Leave them alone unless the person asks, or comments on a result. Change one at a
time.

- `steps`: 4 is what the speed LoRA is made for. 6 or 8 took up to 60% longer and
  looked the same.
- `shift`: 5. 8 changed nothing visible.
- `cfg`: 1 with the speed LoRA. A checkpoint that is not distilled (its page says
  20 to 40 steps) runs with `speed_lora` 0, more steps and `cfg` 3 to 6, and takes
  far longer: `use_file` sets this from its page.
- `nag`: 0. At cfg 1 the negative prompt does nothing; `nag` 11 makes it count
  (needs KJNodes). Use it only when the person wants something kept out of the clip
  ("no camera shake", "no text") and the prompt alone did not do it.
