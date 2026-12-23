# Wan 2.2: the values of the recipe

Leave them alone unless the person asks, or comments on a result. Change one at a
time.

- `steps`: 4 is what the speed LoRA is made for. 6 or 8 took up to 60% longer and
  looked the same.
- `shift`: 5. 8 changed nothing visible.
- `cfg`: 1 with the speed LoRA. A checkpoint that is not distilled (its page says
  20 to 40 steps) runs with `speed_lora` 0, more steps and `cfg` 3 to 6, and takes
  far longer: `use_file` sets this from its page.
- `nag`: 0. At cfg 1 the negative prompt does nothing; `nag` 11 makes it count
  (needs KJNodes). Use it only when the person wants something kept out of the clip
  ("no camera shake", "no text") and the prompt alone did not do it.
