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
One flowing paragraph in plain English and in the present tense, 4 to 8 sentences, in the
order things happen; no shot list or numbered shots. With a start image, it already shows
what things look like: write what moves, what the camera does and what is heard. With
`text_to_video`, open with the shot size and the look, then the place and its light, and
who is there (age, hair, clothes). With `first_last`, say how the first picture becomes
the second. With `image_at`, describe the scene, what leads to the image, then what
follows. With `extend`, write what happens next, not what already happened.

- A verb in every sentence: "she lifts the cup and blows on it, then looks up". Feelings
  as the body shows them ("her jaw tightens"), not "she is sad".
- A pause has to be written: "she waits a beat, then turns".
- The camera, when it matters, and what is in view when it stops: "the camera pushes in
  until her face fills the frame", "handheld, following him", "static frame".
- Speech, in quotes, with who says it, how, and the language or accent: `the man says
  quietly in Brazilian Portuguese, "Vamos embora."` Keep a line short: a few words a second.
- Sounds and music: "rain on the window", "soft piano". Say "no music" or "silence" when
  the person wants none: it always adds sound.
- One kind of light in a shot, few people, simple motion. Words on screen: one or two,
  large, and they can come out misspelt.

There is no negative prompt: say what you want.
One continuous take per clip, unless the person asks for cuts.

## Fast movement
For fast body action (running, dancing, fighting) in `run_workflow`, set
`motion_lora` 0.4: less smearing. Not in scenes or still or talking shots. If `mvmt_ltx_25_500.safetensors` is not in `loras`, install
it with `install_package` (0.42 GB, Civitai); without a Civitai token tell the person
and go on without it. Its author asks for credit.

## Before the next call: does the request need one more part?

This part is not in this text. When the request matches, your next call is the one below,
before `run_workflow` or `plan_scene`.

- More than one shot in the same clip: a cut, a dissolve, a montage, "first this, then a close-up
  of that", the camera going back and forth between people: [cuts](references/cuts.md).
