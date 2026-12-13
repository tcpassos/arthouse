# Wan 2.2: writing a clip

This guide is provisional: the model has not been measured on this setup yet.

## How a video is made
1. Start from an image: one made with `render`, or brought in with `import_image`.
2. Run `wan22.image_to_video` with that image's `generation_id` and a prompt. It
   makes up to 5 seconds.
3. Show the person the clip before going on.
4. For a longer video, run `wan22.extend` on the result, with a prompt for what
   happens next. It returns the whole video. To go on, always pass the newest id.

The clip keeps the image's proportions. A run takes a minute or more: a result that
comes back "running" is collected with `get_generation`.

## The prompt
Write in plain English what happens, not what the image looks like: the image
already shows that. One prompt describes one clip.

- What moves and how: "she turns her head toward the window and smiles".
- What the camera does, when it matters: "slow push in", "the camera pans left",
  "static shot".
- Keep it to one or two actions. Five seconds is short.

For `extend`, describe only the next few seconds, continuing from where the last
clip ended.

## The values of the recipe
Leave them alone unless the person asks, or comments on a result. Change one at a
time.
