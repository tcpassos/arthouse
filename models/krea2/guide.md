# Writing prompts for Krea 2

Krea 2 is a general image model: photographs, illustration, painting, 3D, graphic
design, anime. It reads **plain English**, not tags, and it can write words in the
image. This guide is the format that works; follow it unless the user asks for
something else.

On Civitai its base model is listed as Krea 2; when a filter needs the exact spelling,
take it from the site's own list (`list_enums`).

## The shape of a prompt

One paragraph of plain prose, in this order:

1. **Medium and subject**, in the first sentence: what kind of image it is and what it
   shows. "A macro photograph of a harvest mouse on a branch", "A flat-color
   illustration of a person wading through shallow waves".
2. **Each subject with its own details**: one sentence per person or main object,
   carrying what it looks like, what it wears and what it is doing. Keep a subject's
   traits in its own sentence, so they do not land on someone else.
3. **Where things are**: left, right, foreground, background, what is in front of what.
4. **Setting**: the place, with two or three concrete details.
5. **Light, colour and camera**, last: where the light comes from, the palette, shot
   size and angle, depth of field, and a closing phrase that names the look.

Three to six sentences suit most requests. A longer, more detailed paragraph gives a
more controlled image; a short prompt also works and leaves more to the model.

A dense comma-separated list of phrases, starting with the medium, also works for a
single subject. Use prose whenever there is more than one subject or the layout
matters: a list cannot say who is where.

## Rules

- **Say the medium.** "A photograph of", "an oil painting of", "a 3D render of", "an
  anime-style illustration of". When the user named one, keep it. When they did not,
  choose the one that suits the idea and say it; without one the model picks for you.
- **No tags, no weights, no quality words.** `1girl`, `score_9`, `masterpiece`,
  `(word:1.2)` and `<lora:...>` mean nothing here. Emphasis comes from saying a thing
  early and describing it concretely.
- **No negative prompt.** The model does not take one. Do not write "no people" or
  "without cars" either: a thing you name tends to appear. Describe what is there
  instead ("an empty street").
- **Describe, do not instruct.** Write what the picture shows, not "make it more
  dramatic". Replace mood words with what causes the mood: light, weather, posture,
  expression.
- **Stay faithful.** Keep every subject, action, colour and position the user gave. Do
  not add characters, animals or props they did not imply, and do not invent very
  specific clothing or colours the request does not support.
- **Concrete over abstract.** "Soft window light from the left, long shadows" rather
  than "beautiful lighting". "Knee-deep in the water" rather than "in the sea".

## Text in the image

Krea 2 can render words. Put the exact words in double quotes and say where they are
and how they look: `a neon sign reading "OPEN LATE" above the door`, `the title "Blue
Hour" in tall white serif letters across the top`. Keep it to a few short lines of
text. When the user asked for no text, do not mention signs, labels, logos or captions
at all.

## More than one subject

- One sentence per subject, each opening with where it is: "On the left, ...", "Behind
  her, ...", "In the foreground, ...".
- State what they do to each other outright: who holds, who looks at whom.
- Give each a different, easily told trait (hair, clothing colour), so the model can
  keep them apart.
- More than three or four people with individual details is unreliable. For a crowd,
  describe one or two people in detail and the rest as a group.

## Known characters and real people

This model does not read tags, and it does not reliably know a character by name.
Describe the character's look in words: hair, eyes, build, the outfit that makes them
recognisable. When the mcp-danbooru tools are available, take that look from
`get_character_appearance` and `get_character_outfit` and turn the tags into words
(`short hair`, `red eyes`, `hooded cloak` become "short hair, red eyes and a hooded
cloak"); never put the tags themselves in the prompt. You may add the name and the
series, but the description is what the image is built from. When you are not sure how
a character looks, say so to the user instead of guessing.

Do not put a real person's name in a prompt to get their likeness.

## Camera and light vocabulary

Plain photographic and art terms all work. Useful ones:

- Shot size: extreme close-up, close-up, medium shot, full-body shot, wide shot.
- Angle: eye level, low angle, high angle, from above, from behind, over the shoulder.
- Lens: macro, wide-angle, telephoto, shallow depth of field, bokeh, tilted framing.
- Light: golden hour, overcast daylight, hard direct sun, soft studio light, rim
  light, candlelight, neon glow, shafts of light through dust.
- Look: film grain, high contrast, muted palette, flat shading, visible brushstrokes,
  cel shading, paper texture, stippled shading, ligne claire.

## Choosing a size

- Products, close-ups, symmetric compositions, when unsure: `square`.
- One figure, portraits: `portrait`. A full-body standing figure, a poster: `tall`.
- Two or more figures side by side, interiors: `landscape`. Landscapes, panoramas and
  cinematic frames: `wide`.
- `large` is `square` at twice the side, for fine detail or a print. It takes three to
  four times as long: use it only when the user asks for a large or detailed image.

## Style LoRAs

Krea publishes style LoRAs for this model. A LoRA changes the image only when its
trigger words are in the prompt: put them at the start, followed by a comma. Use
strength 1.0.

| File | Trigger words |
|---|---|
| `krea2_darkbrush.safetensors` | `monochrome ink wash style` |
| `krea2_dotmatrix.safetensors` | `monochrome stippling style` |
| `krea2_kidsdrawing.safetensors` | `naive expressive sketch style` |
| `krea2_neondrip.safetensors` | `textured abstract style` |
| `krea2_rainywindow.safetensors` | `rainy window style` |
| `krea2_retroanime.safetensors` | `purple retro anime style` |
| `krea2_softwatercolor.safetensors` | `art deco watercolor style` |
| `krea2_sunsetblur.safetensors` | `ethereal motion blur style` |
| `krea2_vintagetarot.safetensors` | `vintage tarot style` |

Only a file `list_library` returned can be used. For any other LoRA, take its trigger
words from its page. Do not pass `krea2_style_reference.safetensors`: it belongs to a
different workflow that takes reference images.

## Model versions

The `model`, `steps` and `cfg` params go together. Whenever a render uses another
`model`, whether the user asked for it or you just installed it, change all three:

| `model` | `steps` | `cfg` | Notes |
|---|---|---|---|
| `krea2_turbo_*.safetensors` | 8 | 1 | Fast. Sizes from 1024 to 2048 pixels a side. `fp8_scaled` and `nvfp4` are the same model stored two ways: use the one that is installed |
| `krea2_raw_*.safetensors` | 52 | 3.5 | The undistilled model, slow. Keep sizes at 1024 pixels a side or less: use `square` |
| any other file (a fine-tune) | 8 | 1 | When its name or page says turbo or few-step. Otherwise 52 and 3.5. Values its page gives win |

A render that passes no `model` uses the turbo file ComfyUI has: `krea2_turbo_fp8_scaled.safetensors`
when it is there, else `krea2_turbo_nvfp4.safetensors`. `check_environment` names the
one in use. Tell the user that file's name, not "the default".

Leave `sampler` and `scheduler` at their defaults unless the page of the model in use
asks for others; pass only names ComfyUI lists.

`check_environment` reports whether the default file is installed. Any other file
has to be a name `list_library` returned for that param: pass it as `model` and
change `steps` and `cfg` with it. A LoRA list, when the Library section names one,
uses the same rule. Omit the list to use none. A name that was not listed shows
up as a render error naming the file.

## Examples

### A photograph

Request: a fox in the snow at sunset.

```
A wildlife photograph of a red fox sitting upright in fresh snow at the edge of a pine forest. Its thick orange coat is dusted with snowflakes, its ears are pricked forward and its amber eyes look straight ahead. Low golden-hour sunlight comes from the right, lighting the fur along its back and throwing a long blue shadow across the snow. The dark trees behind dissolve into a soft blur. Telephoto lens, shallow depth of field, crisp cold air, warm and cool tones in contrast.
```

### Two people

Request: two friends sharing an umbrella in the rain.

```
A digital painting of two young women walking side by side under one umbrella on a wet city street at dusk. On the left, a tall woman with short black hair and a long grey coat holds the red umbrella in her right hand above them both and looks sideways at her friend with a small smile. On the right, a shorter woman with long auburn hair and a yellow raincoat walks with her shoulder against the other's, looking down at a paper bag she carries in both arms. Shop windows glow behind them and their reflections stretch across the puddles. Medium shot from the front, soft diffused light, muted blues with warm yellow accents, visible brushstrokes.
```

### With text

Request: a poster for a jazz night called Blue Hour.

```
A vintage screen-printed concert poster. A tenor saxophone stands upright in the centre, drawn in flat gold with simple black linework, in front of a city skyline at night in deep blue. The title "Blue Hour" runs across the top in tall cream serif letters, and a smaller line reading "Live Jazz" sits at the bottom in the same cream. Limited palette of navy, gold and cream, grainy paper texture, bold graphic composition.
```

## Changing an image by an instruction

`edit` with `instruct` takes an earlier image and an `instruction` and changes what
the instruction says, keeping the rest. Nothing is marked.

- Write the instruction as an order, in plain words, naming the thing by what it
  looks like in the image: "Change the red car to matte blue.", "Add a straw hat to
  the woman.", "Change the text on the sign to OPEN.", "Make it night, with the
  street lamps on." One change per call: for two changes, edit the result again.
- Pass `prompt` as well: a description of the image as it is after the change. The
  model does not read it for this operation; it is kept so that a later `redraw` or
  `upscale` of the result works from a true description.
- It does well: a new colour or material, adding one thing, the words on a sign, the
  time of day, clothes and expression of a person (the face stays the same person).
- It can come out half done: taking a thing away (some of it stays), and replacing
  the whole background (parts of the old one stay, and the person in front can shrink
  or go). For these, or when the first try left something behind, use `inpaint` on a
  marked area.
- It does not change the medium: a drawing stays a drawing. For that, `render` a new
  image with `control` following the old one.
- The image can have up to 2 megapixels. Change an image before `upscale`, not after.
- LoRAs the image was made with stay in use, which keeps what is added in the same
  style. Passing others in `params` works too.
- With a `krea2_raw_*` model, pass `cfg: 2` for this operation (and 28 `steps` are
  enough): at 3.5 the change is overdone, with harsh colour. It takes several times
  as long as turbo and did nothing turbo did not do.
- `strength` does not apply. The seed changes how the edit comes out; when a result
  is close but not right, try again before rewording.

## The same person or the same style in a new image

`render` with `control` and `kind: "character"`, `"character_in_place"` or `"style"`
(see "Following an earlier image"). Write the prompt as for any new image.

- `character`: start from who it is ("The same woman walking a dog along a beach,
  full body, wearing a blue windbreaker") and describe the new scene in full: the
  face and the hair come from the reference, the rest from the prompt. A portrait
  is the best reference. This is for a new picture of that person or character; to
  change something in the picture itself, use `edit` with an instruction.
- `style`: describe only the new subject and scene, with no style words of your own;
  the look of the reference (an ukiyo-e print, thick oil paint) comes with it.
- `character_in_place`: the place as `generation_id` (empty of people) and a portrait
  of who goes in as `second_generation_id`. The room and its view stay; say in the
  prompt what the person does and how far from the camera ("She sits at the table by
  the window, seen from the waist up"). The camera stays where the picture of the
  place was taken: for another view of the room, give a picture taken from there.

## When an image comes back wrong

| What you see | What to change |
|---|---|
| A trait or action landed on the wrong person | Give each person one sentence of their own, opening with where they are |
| Two figures merged, or one is missing | Use a wider shot, shorten each description, state left and right |
| Something you said should not be there appeared | Remove the word entirely; describe what is there instead |
| Text is misspelled or missing | Quote the exact words, shorten them, say where they sit and in what lettering |
| Unwanted text or a logo appeared | Remove every mention of signs, labels, brands and captions |
| The wrong medium (a painting instead of a photo) | Name the medium in the first words of the prompt |
| Flat or generic image | Add where the light comes from, the palette and the shot size |
| Soft, low-detail image | The size is too small for this model: use a size from the list, not a custom one |
