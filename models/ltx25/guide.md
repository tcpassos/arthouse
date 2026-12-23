# LTX 2.5: clips with sound

## Which workflow
- `ltx25.image_to_video`: a clip that starts at an image (made with `render`, or
  brought in with `import_image`). The usual way.
- `ltx25.text_to_video`: no image, only the prompt; `aspect` sets the proportions.
  Prefer an image first when the look matters: the person sees it before the clip.
- `ltx25.first_last`: from `image` to `end_image`, two different pictures of the
  same scene. `end` similar ends near the image (its pose and framing), not on it.
- `ltx25.image_at`: `image` appears at a moment inside the clip, not at its start
  (`position` 0.5 is the middle; 2 s of 5 s is 0.4). The model makes the rest.
- `ltx25.loop`: starts and ends on the same image, to play over and over. Nothing
  guides the sound across the seam, so it may jump: ask for a steady sound (rain,
  a room, a hum) or "silence" rather than speech or music.
- `ltx25.extend`: continues a video (24 fps, one made here) from its last frames
  and returns the whole video, `add_seconds` longer (up to 30 s and 1664 px in;
  a silent video gets sound only where it grows). Run it again for more. The new
  sound does not follow the old one: it can come in louder or different, after a
  short pause. Warn the person when the sound matters (speech, music).

Each makes up to 10 seconds, picture and sound together. Show each clip before
going on. A result that comes back "running" is collected with
`get_generation`, the usual case here. On a 48 GB card, with the
package's own model, 5 seconds take 2 to 3 minutes and 10 seconds 3.5 to 5, the
model's loading included; a LoRA adds about half a minute, a GGUF or dev file more.

The clip keeps the image's proportions; `megapixels` sets its size (0.9 by default,
about 1280x720); `extend` keeps the video's. `video.interpolate` keeps the sound.

## Scenes
In a scene each block keeps its own sound, crossfaded into the next: keep each line of
speech inside one block. No "smoother" here: the clips are 24 fps already.

## The prompt
One paragraph in plain English, in the order things happen, as a shot list would
say it. With a start image, it already shows what things look like: write what moves,
what the camera does and what is heard. With `text_to_video`, describe the scene
too. With `first_last`, say how the first picture becomes the second. With
`image_at`, describe the scene, what leads to the image, then what follows. With
`extend`, write what happens next, not what already happened.

- What moves and how: "she lifts the cup and blows on it, then looks up".
- The camera, when it matters: "push in", "handheld, following him".
- Speech, in quotes, with who says it and how: `the man says quietly, "We should
  go."` Keep a line short: a few words a second.
- Sounds and music: "rain on the window", "soft piano".
- Say "no music" or "silence" when the person wants none: it always adds sound.

There is no negative prompt: say what you want.

## LoRAs
A LoRA made for LTX 2.5 (its page names "LTXV 2.5") goes on with `loras`;
LTX-2 and LTX-2.3 ones do not fit.

For fast body action (running, dancing, fighting) in `run_workflow`, set
`motion_lora` 0.4: less smearing. Not in scenes or still or talking shots. If `mvmt_ltx_25_500.safetensors` is not in `loras`, install
it with `install_package` (0.42 GB, Civitai); without a Civitai token tell the person
and go on without it. Its author asks for credit.

## Another checkpoint
`use_file` takes another LTX 2.5 transformer from `diffusion_models`: a distilled
one (int8, fp8, bf16) runs as the package's own; a `.gguf` needs city96's
ComfyUI-GGUF node. A "dev" file needs `speed_lora` 1 (Lightricks' distilled LoRA;
`use_file` sets it when the name or page says dev): if
`ltx-2.5-22b-distilled-lora-450-bf16.safetensors` is not in `loras`, tell the person
it is 8.9 GB and, if they agree, install it with `install_file` (kind `lora`) from
`https://huggingface.co/Lightricks/LTX-2.5/resolve/main/loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors`.
Without it a dev file comes out smeared. INT4, W4A8 and all-in-one files don't fit.
