# Another side of a place

These workflows take one picture of a place and return the same place with the
camera moved. They read no prompt of their own: the choices write it.

- `angles.angle`: `turn` (none, left, right, opposite), `height` (eye, high,
  low) and `distance` (same, closer, farther). left and right go about 45
  degrees; opposite is the far corner, looking back. Change at least one: all
  three at their default give the same picture back.
- `angles.angle_part`: one part of the place up close, named in English in
  `part` ("the counter and the coffee machines", "the windows"). The camera
  faces it; `height` and `distance` still apply.

There is no "from behind": turned all the way round, the model mirrors the
picture. What the picture did not show is made up (a door, a fridge), so make
two and let the person choose. Best on a picture with no people in it.

On the Elements page, a place's "+ View" makes a view with these and keeps the
choices, so the person can make it again from a new main picture.
