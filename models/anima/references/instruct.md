# Anima: changing an image by an instruction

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
