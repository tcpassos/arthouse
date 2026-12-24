# Other files for MiniMax H3

## LoRAs
A LoRA made for MiniMax H3 (fl2va, the "pruned" file when there are two) goes on with
`loras`; prefer fl2va: one made for ref2va may do little. The package runs its own turbo
LoRA: don't add another. If the page's strength looks overdone, lower it.

## Another checkpoint
`use_file` takes another H3 fl2va build from `diffusion_models`. One with a turbo merged in
needs `speed_lora` 0, with its page's steps and sampler. A ref2va file does not fit these
workflows: it is for the package `h3_ref`. A "hybrid" is, by its authors, one file for both:
`use_file` in each package. None was tested here.
