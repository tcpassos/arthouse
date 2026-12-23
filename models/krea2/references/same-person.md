# Krea 2: the same person or style in a new image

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
