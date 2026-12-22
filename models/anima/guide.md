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

<block 2: one segment per character>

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
   `1boy, 1girl`, `1other`. Count people only (see "Mecha, creatures and objects").
   For an image with no people: `no humans`.
4. each character's identity tag: the name the series uses, lowercase, family name
   first where the series does (`ikari shinji`), with the series in brackets only when
   the name alone is ambiguous (`fern (sousou no frieren)`). Confirm it with
   `check_tags`, or find it with `search_characters` (both from mcp-danbooru). For a
   known character, `get_character_tags` returns how they look; see "Known characters".
5. the series name, once, lowercase with spaces
6. at most one pose or interaction tag: the one the image is about (`holding hands`,
   `hug from behind`, `eating`). It may be something only one character does; the
   sentences say who. Prefer the specific action to a generic posture such as
   `sitting`, which adds nothing the sentences do not already say.
7. for an image with no people, `scenery` after `no humans`

Block 1 holds only facts about **the whole image**. Never put one character's hair,
eyes, clothes or expression here: a loose tag cannot say whose it is, and the model
will put it on the wrong person.

### Block 2 — one sentence block per character

For each character, one or two sentences that name the character **once** and carry
everything about them, in this order: where they are, who they are, what they look
like, what they wear, what they are doing.

```
On the <left|right|...>, <Name>, with <hair, eyes, distinguishing features>, wearing <outfit>, <action>.
```

Separate characters with a blank line. This is where a character's look lives: it
goes in their own sentence and nowhere else.

**Name each character exactly once.** Do not write a line of tags for a character and
then describe them again in prose. Measured on this model: describing each character
twice (a tag header, then a sentence) produced an image split into two comic panels
5 times out of 5 at the wide size, and swapped who was doing what at the tall size.
Naming each once gave a single correct image 3 times out of 3.

An image with no people: write one or two sentences describing the place or object.

### Block 3 — environment

One comma-separated line: setting, then light, then camera. One setting, one shot
size, at most one angle.

`street, pavement, lantern, rain, puddle, dusk, cowboy shot, from side`

On the default Anima-Turbo 1.2b, end the line with `anime coloring`: flat, traditional
anime colours, as its author advises. Without it the model leans 2.5D and dark, and
lights a sunset from behind (a castle came out as a black silhouette); with it the same
seeds came out brighter and cleaner. Leave it out when the user asks for a painted,
2.5D or realistic look, names an artist's style, or a style LoRA is in use.

## Tag spelling

- Lowercase, spaces instead of underscores: `long hair`, `hug from behind`.
- Score tags keep the underscore: `score_7`.
- Use tags that exist. An invented tag is ignored at best. Before rendering, pass
  every tag of blocks 1 and 3 to `check_tags` in one call (characters, series, the
  pose tag, setting, light and camera), leaving out only the quality and rating tags.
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
- **Position first, then action.** "Sitting on the window ledge with one knee
  drawn up, she holds a cup in both hands."
- **Say what the character is doing.** A character reduced to a posture and a facial
  expression gives a stiff image. Name the action and where the hands are.
- **Expression as visible cues.** `blush`, half-closed eyes, a small smile, looking
  away. Not "happy", "intimate", "melancholic".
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

1. **Every attribute stays in its owner's sentence.** Hair, eyes, clothes, expression
   and action belong in that character's own sentence block and nowhere else.
2. **Fix each character in space.** Start each one's sentence with where they are:
   on the left, on the right, in the foreground, behind. Refer to another character
   only at a point of contact, and by name alone, without describing them again.
3. **Give the group room.** With three or more, use `wide shot`, often with
   `from above`, and keep each segment to one sentence so the figures stay separate.

When who-does-what matters (who holds the umbrella, who leans on whom), state it
once from each side, consistently. Never leave the direction to be inferred.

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
- **Block 2:** give it its own sentence block, named once, with where it is, what it
  looks like and what it is doing, exactly as for a person.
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

## Pose and interaction tags

- Plain postures need no weight: `sitting`, `standing`, `lying`, `kneeling`.
- If the image hinges on one specific action and it does not come through, weight
  that single tag: `(princess carry:2)`. Anima needs higher weights than SDXL; 2 is
  a normal value here.
- At most one weighted tag per prompt. Do not weight appearance or quality tags.

## Posture and contact vocabulary

Common, reliable tags for what a body is doing. Use at most one in block 1, and only
when it is what the image is about; otherwise the sentences carry it.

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

These are the forms the model knows. Film terms such as "rim lighting",
"chiaroscuro", "god rays" or "cinematic lighting" are not tags and work poorly.

- Shot size: `close-up`, `portrait`, `upper body`, `cowboy shot`, `full body`,
  `wide shot`
- Angle: `straight-on`, `from side`, `from behind`, `from above`, `from below`,
  `dutch angle`, `pov`
- Focus: `depth of field`, `blurry background`, `bokeh`
- Light: `sunlight`, `dappled sunlight`, `sunbeam`, `light rays`, `backlighting`,
  `sidelighting`, `sunset`, `dusk`, `night`, `moonlight`, `glowing`, `lens flare`,
  `silhouette`, `window shadow`

## Explicit scenes

Use `nsfw` or `explicit` in block 1 when that is the picture. Find the act with `search_tags` and kind `act`, and the state of the body with kind `exposure`.

- The one scene-wide act is the pose tag in block 1 (`cunnilingus`, `fingering`). It names what the image is about.
- Exposure and what someone wears belong in that character's sentence, not in block 1. A loose `nude` or `topless` in block 1 lands on the wrong person.
- Name the body part a mouth or a hand touches, in the doer's sentence and in the receiver's. "Her mouth against her" lands on the chest. "Her mouth between the thighs" says where. A tag such as `cunnilingus` or `fingering` does not choose the spot when two people are in the frame.
- A character lookup from mcp-danbooru gives the character's usual appearance and outfit. It does not give acts. Take those, and any change of clothes the scene needs, from the request and from `search_tags`.
- When the scene leaves a region bare, leave out every garment that covers it. A bare chest drops the shirt, the dress and any other top. Bare hips drop the skirt, the trousers and the underwear. A garment that covers the whole body drops for either. Hair ornaments, earrings and anything else that covers nothing stay.

A popular name is often not the tag. Match the phrase below, put its tag in block 1 as the one pose tag, and copy the geometry into the sentences. Say which character is which. A bare "amazon" or "lotus" is not enough: those words also mean the forest and the flower.

- flying squirrel: `reverse suspended congress`. The receiver is carried in the air facing away, back against the carrier's chest, legs held up and spread under the knees. The carrier stands behind.
- ekiben, or standing carry: `suspended congress`. The receiver is carried in the air face to face, held under the thighs, legs wrapped around the carrier's waist. The carrier stands.
- full nelson: `full nelson`. The carrier stands behind, arms hooked under the receiver's knees, hands locked behind the receiver's neck, legs spread high.
- amazon position: `amazon position`. The receiver lies on their back with legs pushed up. The partner squats over them, driving downward.
- piledriver: `piledriver (sex)`. The receiver rests upside-down on their shoulders, hips up, legs folded over their head. The partner squats above. The sentence also says `folded`.
- manguri: `folded`. The receiver lies on their back folded in half, hips rolled up, legs pushed over their own head. The sentence also says `legs over head`.
- wheelbarrow: `wheelbarrow`. The receiver's hands are on the floor, body horizontal, hips lifted and held by the standing partner behind.
- daisuki hold: `leg lock`. The receiver's legs lock crossed behind the partner's back, face to face, usually while lying or standing.
- lotus position: `upright straddle`. Both sit upright face to face. The receiver straddles the partner's lap, legs wrapped around them.
- reverse lotus: `reverse upright straddle`. The receiver sits on the partner's lap facing away, back against their chest. The partner sits upright.
- mating press: `mating press`. The receiver lies on their back with legs pushed up and folded back. The partner on top presses their full weight down, hips driving downward.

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
| any other file (a fine-tune) | 30-50 | 4-5 | Unless its name or page says turbo, distilled or few-step: then 8-12 and 1. Values its page gives win |

### Anima 2.9B fine-tunes

Some fine-tunes are built on Anima-2.9B (the page or name says 2.9B, such as Nova
Anime AL). They are not distilled: use the steps, cfg and sampler their page gives
(Nova: `euler_ancestral`, 28-30 steps, cfg 5), and expect about 8 times the time of
the default (about 55 s an image on an 8 GB card). Their page's quality tags apply.

- A LoRA made for Anima works on them: arthouse renders with a copy of it fitted to
  the 2.9B model, and the result says so. This needs arthouse on ComfyUI's disk (as
  on a pod); elsewhere the LoRA is used as it is and changes little.
- A LoRA made for 2.9B (its page names a "2.9B" version) only works on a 2.9B model;
  on the default model it changes the wrong layers, and arthouse on ComfyUI's disk
  refuses the render. `list_library` shows, in `blocks`, the
  model size each file is for (28 for Anima, 40 for 2.9B). When a LoRA page has both
  versions, install the one for the model in use.
- `character` works on them. `instruct`, `pose`, `lines`, `depth` and `style` were
  not measured there.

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
safe, 1girl, frieren, sousou no frieren, sitting

Frieren, an elf with long white hair in twintails, green eyes and pointy ears, wearing a white capelet over a striped shirt, a white skirt and black pantyhose, sits sideways in a wooden chair with her legs tucked up, holding an open book in both hands and reading with half-closed eyes and a faint smile.

library, bookshelf, wooden floor, window, sunbeam, light particles, evening, cowboy shot, from side, anime coloring
```

### Two characters

Request: Frieren and Fern sharing an umbrella in the rain.

```
safe, 2girls, frieren, fern (sousou no frieren), sousou no frieren, shared umbrella

On the left, Fern, with long purple hair, blunt bangs and purple eyes, wearing a black robe over a white dress, holds the umbrella in her right hand above them both and looks sideways with a small frown.

On the right, Frieren, an elf with long white hair in twintails, green eyes and pointy ears, wearing a white capelet over a striped shirt and a white skirt, walks with her shoulder against Fern's, eyes down on an open grimoire held in both hands.

street, pavement, lantern, rain, puddle, dusk, cowboy shot, from side, anime coloring
```

A near-identical prompt was rendered and gave the scene as written. Note what it does:
`shared umbrella` is the one scene-wide tag in block 1; each girl is named once, with
her look and her action in the same sentence; each sentence opens with left or right;
and who holds the umbrella is stated outright.

## Changing an image by an instruction

`edit` with `instruct` takes an earlier image and an `instruction` and changes what
the instruction says, keeping the rest. Nothing is marked.

Write the `instruction` as a short prompt of two blocks:

```
safe, 1girl, solo

Change the green trench coat to a red trench coat.
```

- Block 1 is the lead tags of the image as it is: the quality tags it was made with
  (none on the default model), the safety tag it was made with, and the count
  (`1girl, solo`, `2girls`, `no humans`). Never leave the safety tag out: without
  `safe` the model has put a suggestive character into a scene that had none. Add the trigger of a style LoRA the image was made with.
- Block 2 is the change, as one order in plain English words that names the thing by what it
  looks like: "Add a wide-brimmed straw hat on the woman's head.", "Replace the
  background with a sandy beach and the sea.", "Change the red sofa to a blue sofa."
  One change per call: for two changes, edit the result again.
- Pass `prompt` as well: the full prompt of the image as it is after the change,
  written as for a render. The model does not read it for this operation; it is kept
  so that a later `redraw` or `upscale` of the result works from a true description.
- It does well: a new colour for clothes or furniture, adding one thing, an
  expression, a whole new background behind a character.
- Small things near the change can go with it (a mug on the table where a vase was
  added). Say "keep the mug" when something close has to stay.
- It does not take things away reliably, and "make it night" changes little. For
  these use `inpaint` on a marked area, or a new `render`.
- Only the sizes of the list work: change an image before `upscale`, not after.
- LoRAs the image was made with stay in use. `strength` does not apply. When a result
  is close but not right, try another seed before rewording.
- It runs at the image's own `steps`, `cfg` and sampler, as the other edits do.
  Leave `params.cfg` out. On a model that is not distilled (cfg 4 to 5) that makes
  it follow the instruction better than cfg 1 would, and take about 70% longer than
  at cfg 1 on the same model.
- Above cfg 1 the negative prompt takes effect: the image's own negative is used, so
  it must not name what the instruction adds (no `hat` in it when adding a hat).
  When it does, pass `negative_prompt` without that word: it replaces the image's own.
- It changes the whole picture: in a shot of two people it can give the change to
  the wrong one. To change one person among several, mark the area and `inpaint`.

## The same character or the same style in a new image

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

## When an image comes back wrong

| What you see | What to change |
|---|---|
| The image is split into two panels, like a comic | A character is described twice. Name and describe each one exactly once |
| A trait or action landed on the wrong character | It was in block 1, or the character is described in two places. Put it in its owner's sentence only |
| Two figures merged, or one is missing | Shot is too tight. Use `wide shot`, shorten each segment, state left and right |
| The action is not happening | Name it in the sentence, and make the block-1 pose tag that action, weighted, replacing a generic one (`sitting` becomes `(eating:2)`). That is one change |
| Characters look at the viewer when they should not | Name what each one looks at in their sentence |
| A camera or other object appeared | Remove the literal word (camera, frame, lens) from the sentences |
| Wrong mood or flat light | Replace mood words with one or two light tags from the list |
| Stiff, posed figures | Describe an action with the hands instead of a posture |

Change one thing at a time and keep the seed, so you can tell what the change did.
