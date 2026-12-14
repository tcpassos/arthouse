# LTX 2.5: a clip with sound

## How a video is made
1. Start from an image: one made with `render`, or brought in with `import_image`.
2. Run `ltx25.image_to_video` with that image's `generation_id` and a prompt. It
   makes up to 10 seconds, picture and sound together.
3. Show the person the clip before going on.

The clip keeps the image's proportions; `megapixels` sets its size (0.9 by default,
about 1280x720). A
result that comes back "running" is collected with `get_generation`. This package
has not been measured on a pod yet: say so if the person asks how long it takes.

LTX 2.5 has no `extend`. For a longer video, make another clip from a fresh image
of the same proportions, with the same `megapixels`, and put the two together with
`video.join`, which takes two clips of the same size. `video.interpolate` keeps
the sound.

## The prompt
One paragraph in plain English, in the order things happen, as a shot list would
say it. The image already shows what things look like: write what moves, what the
camera does and what is heard.

- What moves and how: "she lifts the cup and blows on it, then looks up".
- The camera, when it matters: "slow push in", "handheld, following him".
- Speech, in quotes, with who says it and how: `the man says quietly, "We should
  go."` Keep a line short: a few words a second.
- Sounds and music: "rain on the window", "a crowd murmurs", "soft piano".
- Say "no music" or "silence" when the person wants none: the model adds sound
  whether asked or not.

There is no negative prompt: say what you want, not what to avoid.

## LoRAs
A LoRA made for LTX 2.5 (its page names "LTXV 2.5" or Lightricks/LTX-2.5) goes on
the model with `loras`, as for the other packages. Others do not fit this model.
