# MiniMax H3: clips with stereo sound, up to 15 seconds

## Which workflow
- `h3.image_to_video`: a clip that starts at an image (made with `render`, or
  brought in with `import_image`). The usual way.
- `h3.text_to_video`: no image, only the prompt; `aspect` sets the proportions.
  Prefer an image first when the look matters: the person sees it before the clip.
- `h3.first_last`: from `image` to `end_image`, two pictures of the same
  scene. `end` similar ends near the image (its framing and place, a pose of its own), not on it.
- `h3.image_at`: `image` appears at a moment inside the clip, not at its start
  (`position` 0.5 is the middle; 2 s of 5 s is 0.4). The model makes the rest.
- `h3.loop`: starts and ends on the same image, to play over and over. Describe a
  movement that comes back to where it began, with a steady sound (rain, a hum) or
  "silence", not speech or music: nothing guides it across the seam.
- `h3.extend`: continues a video (24 fps, one made here) from its last 22 frames and
  their sound, and returns the whole video, `add_seconds` longer (up to 30 s and
  1344 px in). Run it again for more. Faces lose detail first over many runs.

Each makes 5 to 15 seconds, picture and sound together: there is no shorter clip. extend adds 4 to 14 s to a video.
Show the person each clip before going on. A result that comes back "running" is
collected with `get_generation`, which is the usual case here. On a 48 GB card at the
default 0.4 MP, 10 seconds take about 3.5 to 4.5 minutes, 15 seconds about 6.
`megapixels` 1.0 is the model's own size and the sharpest, but about 3 times slower
(10 s in about 12 minutes): offer it for a final clip, not for trying things out.

The clip keeps the first image's proportions; `extend` keeps the video's size.
`video.interpolate` keeps the sound.

## Scenes
Each block keeps its own sound, crossfaded into the next: keep each line of speech
inside one block. No "smoother" here: the clips are 24 fps already. A block is at
least 5 seconds (4 when it continues the one before).

## The prompt
One paragraph in plain English, scene first, then what happens in order, with the
sound in the same paragraph. With an image at the start, it already shows what things look like:
write what moves, what the camera does and what is heard. With `text_to_video`,
describe the scene too. With `first_last`, say how the first picture becomes the
second. With `image_at`, describe the scene, what leads to the image, then what
follows. With `extend`, write what happens next, not what already
happened.

- What moves and how: "she lifts the cup and blows on it, then looks up".
- The camera, when it matters: "slow push-in", "static camera", "low-angle".
- Cuts inside one clip work: "Cut to a close-up of her hands".
- Speech, in quotes, with who says it, the language and how: `she says softly in
  Brazilian Portuguese, "Você chegou bem na hora."` A few words a second.
- Sounds and music: "rain drumming on the roof", "a bus engine and the hiss of its
  brakes", "soft lo-fi music".
- Text on screen, in quotes, comes out legible: `a neon sign reads "OPEN LATE"`.
- Say "no music" or "silence" when the person wants none.

There is no negative prompt: say what you want.

## LoRAs
A LoRA made for MiniMax H3 (fl2va, the "pruned" file when there are two) goes on with
`loras`; prefer fl2va: one made for ref2va may do little. The package always runs a turbo LoRA (8 steps): don't
add another turbo or "lightning" one. If the page's strength looks overdone, lower it.

## Another checkpoint
`use_file` takes another H3 fl2va build from `diffusion_models` (the templates'
`minimax_h3_fl2va_pruned_int8_convrot.safetensors`, 21 GB, or fp8/bf16 ones). The
ref2va files are another model and don't fit these workflows.

## Licence
The model's licence does not cover use, nor the videos made, in the European Union,
the United Kingdom, South Korea or the United States. Say this once, before the first h3 clip of a conversation; for more,
point them to https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE.
