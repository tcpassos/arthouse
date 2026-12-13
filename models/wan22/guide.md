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

Each `extend` drifts a little from the first image: colours get warmer and details
change. After two or three, tell the person, and offer to start a new clip from a
fresh image instead.

## The prompt
Write in plain English what happens, not what the image looks like: the image
already shows that. One prompt describes one clip.

- What moves and how: "she turns her head toward the window and smiles".
- What the camera does, when it matters: "slow push in", "the camera pans left",
  "static shot".
- Keep it to one or two actions. Five seconds is short.

For `extend`, describe only the next few seconds, continuing from where the last
clip ended. It keeps the LoRAs and the recipe values of the clip it continues;
pass `loras: []` to go on without them.

## The values of the recipe
Leave them alone unless the person asks, or comments on a result. Change one at a
time.

- `steps`: 4 is what the speed LoRA is made for. 6 or 8 took up to 60% longer and
  looked the same in our tests.
- `shift`: 5. Raising it to 8 changed nothing visible.
