# Other files for MiniMax H3

## LoRAs
A LoRA made for MiniMax H3 (fl2va, the "pruned" file when there are two) goes on with
`loras`; prefer fl2va: one made for ref2va may do little. The package runs its own turbo
LoRA: don't add another. If the page's strength looks overdone, lower it.

## Another checkpoint
`use_file` takes another H3 fl2va build from `diffusion_models`. One with a turbo merged in
needs `speed_lora` 0, with its page's steps and sampler. A ref2va file does not fit these
workflows: it is for the package `h3_ref`. A "hybrid" is, by its authors, one file for both:
`use_file` in each package. `10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors` (licences
of MiniMax H3, LTX 2.3 and Krea 2: see its page) ran here from a start image, with `speed_lora` 0, `sampler` `lcm` and 8 steps: right
with one person, 2 of 2; with two, 0 of 2, from a start image that already drew one of them
wrong. Check the start image against their pictures first.
