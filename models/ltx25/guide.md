# LTX 2.5: clips with sound

## Which workflow
- `ltx25.image_to_video`: a clip that starts at an image (made with `render`, or
  brought in with `import_image`). The usual way.
- `ltx25.text_to_video`: no image, only the prompt; `aspect` sets the proportions.
  Prefer an image first when the look matters: the person sees it before the clip.
- `ltx25.first_last`: from `image` to `end_image`, two different pictures of the
  same scene.
- `ltx25.loop`: starts and ends on the same image, to play over and over. The
  picture closes; the sound may jump where it starts over, so ask for a steady
  sound (rain, a room, a hum) or "silence" rather than speech or music.
- `ltx25.extend`: continues a video (24 fps, one made here) from its last frames
  and returns the whole video, `add_seconds` longer (up to 30 s and 1664 px in;
  a silent video gets sound only where it grows). Run it again for more.

Each makes up to 10 seconds, picture and sound together. Show the person each clip
before going on. A result that comes back "running" is collected with
`get_generation`. None of these but `image_to_video` has run on a pod yet (5 s in
about 3 minutes on a 48 GB card): say so if the person asks how long they take.

The clip keeps the first image's proportions; `megapixels` sets its size (0.9 by
default, about 1280x720). `extend` keeps the video's size. `video.interpolate`
keeps the sound.

## The prompt
One paragraph in plain English, in the order things happen, as a shot list would
say it. With an image, it already shows what things look like: write what moves,
what the camera does and what is heard. With `text_to_video`, describe the scene
too. With `first_last`, say how the first picture becomes the second. With
`extend`, write what happens next, not what already happened.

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
the model with `loras`, as for the other packages. Others (LTX-2, LTX-2.3) do not
fit this model.

## Another checkpoint
`use_file` takes another LTX 2.5 transformer from `diffusion_models`: a distilled
one (int8, fp8, bf16) runs as the package's own; a `.gguf` needs city96's
ComfyUI-GGUF node. A "dev" (not distilled) file needs `speed_lora` 1, which puts
Lightricks' distilled LoRA on it: if `ltx-2.5-22b-distilled-lora-450-bf16.safetensors`
is not in `loras`, tell the person it is an 8.9 GB download and, if they agree,
install it with `install_file` (kind `lora`) from
`https://huggingface.co/Lightricks/LTX-2.5/resolve/main/loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors`.
This way of running a dev file is not measured yet. INT4 and W4A8 files
(their own loaders) and files that hold the VAE and text encoder too do not fit.
