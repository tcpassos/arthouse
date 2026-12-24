# MiniMax H3: clips with stereo sound, up to 15 seconds

## Which workflow
- `h3.image_to_video`: a clip that starts at an image (from `render` or
  `import_image`). The usual way.
- `h3.text_to_video`: no image, only the prompt; `aspect` sets the proportions.
  Prefer an image first when the look matters.
- `h3.first_last`: from `image` to `end_image`, two pictures of the same
  scene. `end` similar ends near the image (its framing and place, a pose of its own), not on it.
- `h3.image_at`: `image` appears at a moment inside the clip, not at its start
  (`position` 0.5 is the middle; 2 s of 5 s is 0.4). The model makes the rest.
- `h3.loop`: starts and ends on the same image, to play over and over. Describe a
  movement that comes back to where it began, with a steady sound (rain, a hum), no
  speech or music: nothing guides it across the seam.
- `h3.extend`: continues a video (24 fps, one made here) from its last 22 frames and
  their sound, and returns the whole video, `add_seconds` longer (up to 30 s and
  1344 px in). Run it again for more. Faces lose detail first over many runs.

Each makes 5 to 15 seconds, no less; extend adds 4 to 14.
On a 48 GB card at 0.4 MP, the default, 10 s take about 4 minutes, 15 about 6.
Offer `megapixels` 1.0, the sharpest, after a draft.

The clip keeps the first image's proportions; `extend` keeps the video's size.
`video.interpolate` keeps the sound.

## Scenes
Each block keeps its own sound, crossfaded into the next: keep each line of speech
inside one block. No "smoother" here: the clips are 24 fps already. A block is at
least 5 seconds (4 when it continues the one before). Give `blocks`, not `beats`, also
for one shot: each with a whole prompt in the form below, less the
<Picture 1> line, and `start_plan` for a picture made from the elements.

## The prompt
In English, in the form MiniMax documents, for every call:

```
integrated_multimodal_description: [Shot 1] 2D-animated, a medium shot of the girl at the cafe table. She lifts the cup and blows on it. The camera pushes in with small amplitude. The girl, with a soft low voice (S1), says in Brazilian Portuguese: <d>[Portuguese] Você chegou bem na hora.</d>

overall_soundscape: Rain taps on the window over a quiet room.

non_diegetic_music: N/A
```

- Description: the style and framing, then what happens in order, with the camera and
  the sounds as they come. A cut: `[Shot 2] At 00:03.500, the camera cuts to...`. Text on
  screen in quotes: `a sign reads "OPEN LATE"`.
- `overall_soundscape`: ambience and physical sounds. `N/A` only for total silence.
- `non_diegetic_music`: instruments and tempo, or `N/A` for no music. Never "no music":
  music can still come. Music heard in the scene (a radio) goes in the description.

`image_to_video`, `first_last` and `loop` start with this line, then a blank one:
`For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.`
`first_last`: say how the first picture becomes the second. `image_at`: describe the scene,
what leads to the image, what follows. `extend`: only what happens next. No negative prompt.

### Camera
Say the move as a sentence, with its target: `The camera pans right with large amplitude
at fast speed, revealing the doorway.` Moves: zooms in / out (the lens), pushes in /
pulls out, pans left / right, tilts up / down, trucks left / right (sideways), pedestals
up / down, arcs around, tracks (follows someone), rolls, POV, shakes slightly / strongly,
holds a static shot. Add `with small / large amplitude` and `at slow / fast speed` only
when it is not a normal move.

### Speech
- Only inside `<d>`, word for word, never translated, a few words a second. `[Language]`
  opens it. Outside it: who speaks, how, and (S1), (S2) for each speaker, the same all along.
- The first time, say what the voice is like, so it stays the same: age, pitch, pace,
  accent: `The old man with a slow, raspy voice (S1) says: <d>[English] Sit down.</d>`

## Licence
The model's licence does not cover use, nor the videos made, in the European Union,
the United Kingdom, South Korea or the United States. Say this once, before the first h3 clip of a conversation; for more,
point them to https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE.

## Before the next call: does the request need one more part?

These parts are not in this text. When the request matches one, your next call is the one
that brings it, before `run_workflow` or `plan_scene`.

- A voice off screen, a narrator, a thought heard aloud, singing or humming, several people
  speaking or singing together, a line that crosses a cut or is cut off at the end:
  [speech](references/speech.md).
- The same voice in several videos, a line already recorded: [voice](references/voice.md).
