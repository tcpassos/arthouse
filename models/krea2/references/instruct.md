# Krea 2: changing an image by an instruction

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
