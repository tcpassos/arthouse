# Writing prompts for Anima

Anima is an anime illustration model trained on Danbooru tags, natural-language
captions, and mixes of both. It rewards a prompt that uses **tags for what things
are** and **plain sentences for what is happening**. Write both in English, whatever
language the user writes in: a sentence in another language loses its action. This
guide is the format that works; follow it exactly unless the user asks for something else.

The same format covers every rating, including explicit scenes between adult characters.

## The shape of a prompt

Three blocks, separated by a blank line.

```
<block 1: lead tags, one comma-separated line>

<block 2: the characters, in sentences>

<block 3: environment tags, one comma-separated line>
```

### Block 1 — lead tags

One line, in this order:

1. quality tags, by model (see "Model versions"): none on the default Anima-Turbo
   1.2b, whose author advises against any; `masterpiece, best quality, score_7` on
   the base model and on a fine-tune whose page does not say otherwise;
   `masterpiece, best quality` on the aesthetic model
2. the rating: `safe` (default), `sensitive` (swimwear, mild suggestion), `nsfw`, or `explicit`
3. subject count: boys first, then girls, then others — `1girl`, `2girls`,
   `1boy, 1girl`, `1other`. Count people only: a mecha or a creature is not counted.
   For an image with no people: `no humans`.
4. each character's identity tag: the name the series uses, lowercase, family name
   first where the series does (`ikari shinji`), with the series in brackets only when
   the name alone is ambiguous (`fern (sousou no frieren)`). Confirm it with
   `check_tags`, or find it with `search_characters` (both from mcp-danbooru). For a
   known character, `get_character_tags` returns how they look; see "Known characters".
5. the series name, once, lowercase with spaces; then an artist's style when asked for,
   `@name`. Without `@` it does almost nothing. `check_tags` does not know artists
6. at most one pose or interaction tag: the one the image is about (`holding hands`,
   `hug from behind`, `eating`). It may be something only one character does; the
   sentences say who. Prefer the specific action to a generic posture such as
   `sitting`, which adds nothing the sentences do not already say.
7. for an image with no people, `scenery` after `no humans`

Block 1 holds only facts about **the whole image**. Never put one character's hair,
eyes, clothes or expression here: a loose tag cannot say whose it is, and the model
will put it on the wrong person.

### Block 2 — the characters, in sentences

Name each character **once** and put everything about them beside the name, and nowhere
else: who they are, what they look like, what they wear, what they are doing.

```
<Name>, with <hair, eyes, distinguishing features>, wearing <outfit>, <action>.
```

**Characters side by side share one paragraph: join them with "next to" and end with
the place they share.** "On the left, ... On the right, ..." splits the image into panels:

```
<Name, look, outfit, action> on the left, next to <Name, look, outfit>, who <action> on the right. They are <the place they share>.
```

**Name each character exactly once.** Do not write a line of tags for a character and
then describe them again in prose: that also splits the image, or swaps who does what.

An image with no people: write one or two sentences describing the place or object.

### Block 3 — environment

One comma-separated line: setting, then light, then camera. One setting, one shot
size, at most one angle.

`street, pavement, lantern, rain, puddle, dusk, cowboy shot, from side`

On the default Anima-Turbo 1.2b, end the line with `anime coloring`: flat, traditional
anime colours, as its author advises. Without it the model leans 2.5D and dark, and
lights a sunset from behind (a castle came out as a black silhouette); with it the same
seeds came out brighter and cleaner. Leave it out when the user asks for a painted
or 2.5D look, names an artist's style, or a style LoRA is in use.

## Tag spelling

- Lowercase, spaces instead of underscores: `long hair`, `hug from behind`.
- Score tags keep the underscore: `score_7`.
- Use tags that exist. An invented tag is ignored at best. Before rendering, pass
  every tag of blocks 1 and 3 to `check_tags` in one call (characters, series, the
  pose tag, setting, light and camera), leaving out only the quality, rating and artist tags.
  Use `search_tags` to find the tag for an idea.
- Tags are singular: `lantern`, `puddle`, `ceiling light`, not their plurals.
- A tag that is not found, or that has few posts, is better said in the character's
  sentence, where plain language is always understood.
- A bare first name can be a different tag: `fern` is a plant, the character is
  `fern (sousou no frieren)`. `check_tags` points this out in `see_also`.

## Writing the sentences

- **Write only what the frame shows.** The model draws visible states: position,
  where the hands are, what the face looks like. Cut motive, backstory, inner
  thoughts and any clause starting with "as if". Stop once pose and expression are
  stated.
- **Posture first, then action.** "Sitting on the window ledge with one knee
  drawn up, she holds a cup in both hands."
- **Say what the character is doing.** A character reduced to a posture and a facial
  expression gives a stiff image. Name the action and where the hands are. Write "in
  one hand", never "right hand": the model does not follow which hand. When the user asks
  for one, write it and check the image. Never write "five fingers": a hand that holds
  something can open to show them.
- **To leave out a piece an outfit usually brings, add "no ..." in its owner's
  sentence:** "a black dress and a white apron, no maid headdress". Describing only
  what is worn instead often leaves it in. Check the image: it can stay.
- **Expression and pose: the tag's own words, inside the sentence.** "looks at the viewer
  with a smug smile", "sits in wariza on the floor". Find the tag with `search_tags` or
  `suggest_tags`. In a blind test of 24 scenes the image was right 24 times with the tag
  and 8 with a description alone. An expression tag loose in block 1 often does nothing. A
  pose tag goes in both places. Known not to work: `curtsey`, `raised eyebrow`,
  `biting own lip`.
- **No tag for it? Visible cues:** half-closed eyes, a small smile, looking away. Not
  "intimate" or "nostalgic".
- **Eyes as something else:** the tag only marks the iris. Add what replaces
  them: "two big pink hearts take the place of her eyes, no iris".
- **Say where each character looks.** Left unsaid, characters tend to look at the
  viewer, even mid-action. Name the target in the sentence: "looks down at the book",
  "watches the fire", "looks at Fern".
- **Facing the camera is `looking at viewer`.** Never write "at the camera": it
  draws a camera.
- **State each trait once.** Appearance goes in the "with ..." and "wearing ..." parts
  of the character's sentence. Do not restate it later in the prompt.
- **No semicolons.** Use commas and full stops.

## More than one character

This is where prompts go wrong. Three rules:

1. **Every attribute stays beside its owner's name.** Hair, eyes, clothes, expression
   and action, and nowhere else.
2. **Fix each character in space**, in the one place they share: on the left, on the
   right, in the foreground, behind. Refer to another character only at a point of
   contact, and by name alone, without describing them again.
3. **Give the group room.** With three or more, use `wide shot`, often with
   `from above`, and keep each description short so the figures stay separate.

When who-does-what matters (who holds the umbrella, who leans on whom), state it
outright. Never leave the direction to be inferred.

## Known characters

Look a character up with `get_character_appearance` and `get_character_outfit` (or
`get_character_tags` for both), from mcp-danbooru, and describe them from it rather
than from memory:

- `franchise_tag` and the count tag (`1girl` / `1boy` / `1other`) go in block 1.
- `appearance_tags` hold the traits most pictures of the character share. Turn them into
  the "with ..." part of the character's sentence: `white hair`, `long hair`,
  `twintails`, `green eyes`, `pointy ears` becomes "an elf with long white hair in
  twintails, green eyes and pointy ears".
- `outfit_tags` are what they are usually drawn wearing, most common first. It is a tally,
  not one outfit: pick the pieces that go together for the "wearing ..." part, and
  what the user asked for always wins over it. Another character's outfit comes from
  their `outfit_tags` alone, without their `character_tag`, `franchise_tag` or looks.

No result means there is no data for that character. Use only traits you
are certain of, and tell the user when you are not sure.

## Mecha, creatures and objects

A named non-human subject (a mecha, a monster, a vehicle, a familiar) is treated like
a character in block 2 and unlike one in block 1:

- **Block 1:** add its name tag and its series, but **no count tag** for it. A boy
  facing a giant robot is `1boy`, not `1boy, 1other`.
- **Block 2:** describe it like a person: named once, with where it is, what it
  looks like and what it is doing.
- Say the scale outright when it matters ("towers over the boy", "fills the upper half
  of the image"). Relative size is the thing these scenes most often get wrong.

A near-identical prompt was rendered once and came out as written, with a boy and a
giant mecha:

```
safe, 1boy, ikari shinji, eva 01, neon genesis evangelion, looking up

In the foreground at the bottom center, seen from behind, Ikari Shinji, a boy with short brown hair, wearing a white short-sleeved shirt and black pants, stands on a metal catwalk with his arms at his sides and his head tilted back, looking up.

Behind the catwalk and facing him, EVA 01, a giant purple humanoid mecha with green accents and a single horn on its forehead, towers over the boy, its huge head and shoulders filling the upper half of the image.

hangar, railing, industrial pipe, ceiling light, backlighting, wide shot, from below, anime coloring
```

## Weights

- **`(tag:1.5)` makes one thing stronger**, as a tag or as words in a sentence. Give it
  from the start to the one thing the request is about (action, garment, light,
  weather, framing): the rain asked for, not the umbrella you added. Never to a
  name, a posture or a quality tag.
- Still weak, or the user wants more of it: 2, not higher. Wanted faint: 0.7. If
  only one of two characters does it, put the 2 in their sentence: in block 1 it can
  reach both.

## Posture and contact vocabulary

Reliable tags for what a body is doing. At most one goes in block 1; the
sentences carry the rest.

- Posture: `standing`, `sitting`, `kneeling`, `squatting`, `lying`, `on back`,
  `on stomach`, `crossed legs`, `leaning forward`, `leaning back`
- Movement: `walking`, `running`, `jumping`, `stretching`
- Arms and hands: `arms up`, `arm up`, `arms behind back`, `crossed arms`,
  `hand on own hip`, `hands in pockets`, `outstretched arms`, `waving`, `pointing`,
  `reaching`
- Activity: `reading`, `eating`, `drinking`, `sleeping`
- Two people: `holding hands`, `hug`, `hug from behind`, `arm hug`, `locked arms`,
  `back-to-back`, `face-to-face`, `headpat`, `hand on another's shoulder`,
  `leaning on person`, `head on another's shoulder`, `lap pillow`, `carrying`,
  `princess carry`, `piggyback`, `shared umbrella`
- Gaze: `looking at another`, `eye contact`

## Camera and light vocabulary

These are the forms the model knows. Prefer them to film terms: `backlighting`, not
"rim light"; `light rays`, not "volumetric lighting".

- Shot size: `close-up`, `portrait`, `upper body`, `cowboy shot`, `full body`,
  `wide shot`
- Angle: `straight-on`, `from side`, `from behind`, `from above`, `from below`,
  `dutch angle`, `pov`
- Focus: `depth of field`, `blurry background`, `bokeh`
- Light: `sunlight`, `dappled sunlight`, `sunbeam`, `light rays`, `backlighting`,
  `sidelighting`, `sunset`, `dusk`, `night`, `moonlight`, `glowing`, `lens flare`,
  `silhouette`, `window shadow`

## Words in the image, and photographs

- Words: one, or a very short phrase, and take `english text` out of the negative. For
  more text, use another image model when there is one.
- Anima does not do photographs or realism: say so, and offer another image model when
  there is one.

## The same character or style in a new image

`render` with `control` and `kind: "character"` or `kind: "style"` (see "Following an
earlier image"). Write the prompt as for any new image.

- `character`: keep the character's block in the prompt (hair, eyes, what marks
  them) and write the new pose, clothes and place. At the default strength the
  clothes are the prompt's. If the character is not recognisable, raise `strength`
  to 1.5: the reference's outfit then comes along too. The reference works best as
  an anime picture of one character; a photo of a person gives little more than the
  hair colour.
- `style`: a strongly marked style carries over (pixel art whole; monochrome ink in
  the line and the background). A reference drawn in the model's usual look changes
  almost nothing: say that instead of trying again. For a style the model knows by
  name, an artist tag or style words in the prompt do more.

## Negative prompt

Use this as is:

```
worst quality, low quality, score_1, score_2, score_3, bad anatomy, bad hands, extra digits, extra arms, deformed, blurry, jpeg artifacts, english text, watermark, signature, logo, artist name
```

For an `explicit` rating, append `censored, mosaic censoring`. On Anima-Turbo at cfg 1 the negative prompt has no effect, so that addition only matters on the base or aesthetic model. Add anything else only to fix something you saw in a rendered image.

## Choosing a size

- One figure, portraits: `portrait`. A full-body standing figure: `tall`.
- Two or more figures side by side, wide interiors: `landscape`. Landscapes and
  panoramas: `wide`.
- Close-ups and symmetric compositions: `square`.

## Model versions

The `model`, `steps` and `cfg` params go together. Whenever a render uses another
`model`, whether the user asked for it or you just installed it, change all three:

| `model` | `steps` | `cfg` | Notes |
|---|---|---|---|
| `anima-turbo-v1.2b.safetensors` (default) | 8 | 1 | Fast and stable. No quality tags; `anime coloring` in block 3. At cfg 1 the negative prompt has no effect |
| `anima-aesthetic-v1.1.safetensors` | 30-50 | 4-5 | Higher default quality. Leave `score_*` tags out of both prompts |
| `anima-base-v1.0.safetensors` | 30-50 | 4-5 | Plain default style, most flexible, follows style tags best |
| any other file (a fine-tune) | 30-50 | 4-5 | Unless its name or page says turbo, distilled or few-step: then 8-12 and 1. Values its page gives win. For a 2.9B one, read [anima-29b](references/anima-29b.md) |

Leave `sampler` and `scheduler` at their defaults unless the page of the model in
use asks for others (a fine-tune may name them); pass only names ComfyUI lists.

`check_environment` reports whether the default file is installed. Any other file
has to be a name `list_library` returned for that param: pass it as `model` and
change `steps` and `cfg` with it. A LoRA list, when the Library section names one,
uses the same rule. Omit the list to use none. A name that was not listed shows
up as a render error naming the file.

## Examples

### One character

Request: Frieren reading in a library in the late afternoon.

```
safe, 1girl, frieren, sousou no frieren, (reading:1.5)

Frieren, an elf with long white hair in twintails, green eyes and pointy ears, wearing a white capelet over a striped shirt, a white skirt and black pantyhose, sits sideways in a wooden chair with her legs tucked up, holding an open book in both hands and reading with half-closed eyes and a faint smile.

library, bookshelf, wooden floor, window, sunbeam, light particles, evening, cowboy shot, from side, anime coloring
```

### Two characters

Request: Frieren and Fern sharing an umbrella in the rain.

```
safe, 2girls, frieren, fern (sousou no frieren), sousou no frieren, (shared umbrella:1.5)

Fern, with long purple hair, blunt bangs and purple eyes, wearing a black robe over a white dress, holds the umbrella in one hand and looks sideways with a small frown on the left, next to Frieren, an elf with long white hair in twintails, green eyes and pointy ears, wearing a white capelet over a striped shirt and a white skirt, who looks down at an open grimoire held in both hands on the right. They walk shoulder to shoulder under the same umbrella.

street, pavement, lantern, rain, puddle, dusk, cowboy shot, from side, anime coloring
```

## When an image comes back wrong

| What you see | What to change |
|---|---|
| The image is split into two panels, like a comic | One paragraph, "next to", and the place they share; each described once |
| A trait or action landed on the wrong character | It was in block 1, or the character is described in two places. Put it in its owner's sentence only |
| Two figures merged, or one is missing | Shot is too tight. Use `wide shot`, shorten each description, state left and right |
| The action is not happening | Name it in the sentence and weight it 2: as the block-1 pose tag, replacing a generic one (`sitting` becomes `(eating:2)`), or in its owner's sentence if only one of them does it |
| Characters look at the viewer when they should not | Name what each one looks at in their sentence |
| A camera or other object appeared | Remove the literal word (camera, frame, lens) from the sentences |
| Wrong mood or flat light | Replace mood words with one or two light tags from the list |
| Stiff, posed figures | Describe an action with the hands instead of a posture |

Change one thing at a time and keep the seed, so you can tell what the change did.

## Before the next call: does the request need one more part?

These parts are not in this text. When the request matches a line, your next call is the one
on that line, before `render` or `edit`.

- Change something in a picture that exists (a colour, clothes, an object, an expression,
  the background): [instruct](references/instruct.md), before `edit` with `instruct`. Its
  instruction opens with the picture's own lead tags (quality tags if it had any, its rating,
  the count), then the change.
- A period (90s anime, 1985), or art that is not anime (oil painting, watercolour, collage,
  abstract, engraving): [styles](references/styles.md).
- An explicit scene: [explicit](references/explicit.md).
