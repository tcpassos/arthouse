# MiniMax H3 from references: a clip made from the elements' pictures

`h3_ref.elements_to_video` makes one clip with sound from the pictures of the elements
named in its prompt as `@Name`. There is no start image: do not make one, and pass none.

## When
- One clip with someone, somewhere or something kept in the elements with a picture, and no
  image given to start from.
- Not for: an image the user gave or wants to see and approve first, a scene of several
  clips, no element with a picture. Use the workflow of another package.
- Someone new: `render` their picture, keep it with `elements` (`add`), then come here.

5 to 10 seconds, in one shot with no cuts: give 10 seconds three or four actions in a row.
`aspect` sets the proportions. Offer `megapixels` 1.0 after a draft.

## Who goes in
- Up to 3 pictures: the people first, then the place, then the objects. Any other element
  named, a style, and one with no picture go in by their words; `notes` says which.
- A name with spaces is `@[Mira Sol]`; a look is `@Mira:winter`, which needs a picture of
  its own. One look of each.
- arthouse writes who is in each picture. Never write `<Subject 1>` or `<Picture 1>`.

## The prompt
In English, with exactly these fields, in this order:

```
summary: @Lia hands a letter to @Nina inside @Cafe, in a single shot.

detailed_description:
2D-animated anime, warm afternoon sunlight coming through the window.
[Shot 1] A medium shot inside @Cafe, with the large window on the left. @Lia stands on the left, facing right, holding a sealed white envelope at chest height. @Nina stands on the right, facing left. The camera holds a static shot. @Lia stretches both arms forward and offers the envelope. @Nina looks down at it, raises her right hand and takes it. @Nina looks up at @Lia with a small, surprised smile.

overall_soundscape: Quiet cafe murmur, the rustle of paper. Nobody speaks.

non_diegetic_music: Gentle acoustic guitar, slow tempo.
```

- Write `@Name` every time, in place of the noun: with two people, never "she" or the bare
  name. Do not describe what a picture shows (face, hair, clothes, furniture).
- `detailed_description`: first a line with the medium (2D-animated anime, or realistic
  live-action footage) and the light. Then `[Shot 1]`: the framing, where each person is
  and which way they face, already in the place; then what happens, in order, with hands
  and eyes. One or two actions in 5 seconds. 80 to 160 words.
- The camera as a sentence: `The camera pushes in with small amplitude at slow speed.`,
  `pans left / right`, `tracks`, `arcs around`, `holds a static shot`.
- `overall_soundscape`: ambience and physical sounds. `Nobody speaks.` unless someone does.
- `non_diegetic_music`: instruments and tempo, or `N/A` for none. Never "no music".

### Speech
Only inside `<d>`, word for word, never translated, a few words a second, with who speaks
and how outside it: `@Lia, with a soft low voice (S1), says in Brazilian Portuguese:
<d>[Portuguese] Você chegou bem na hora.</d>`

## Longer
A clip made here has 24 fps: `h3.extend` continues it, when `h3` is installed. It sees only
the last frames, not the elements' pictures: say so to the user, who may come back with
another face if they end the clip turned away.

## Licence
The model's licence does not cover use, nor the videos made, in the European Union,
the United Kingdom, South Korea or the United States. Say this once, before the first h3 clip of a conversation; for more,
point them to https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE.

## Before the next call: does the request need one more part?

- The same voice in several videos, a line already recorded: [voice](references/voice.md).
