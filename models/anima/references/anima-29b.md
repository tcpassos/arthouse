# Anima 2.9B fine-tunes and their LoRAs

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
