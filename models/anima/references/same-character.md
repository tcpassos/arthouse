# Anima: the same character or style in a new image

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
