# Anima: mecha, creatures and objects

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
