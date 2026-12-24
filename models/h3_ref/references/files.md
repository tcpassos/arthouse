# Other files for MiniMax H3 from references

`use_file` takes another H3 build made for reference pictures (its name says ref2va) from
`diffusion_models`. One with a turbo merged in needs `speed_lora` 0, with its page's steps
and sampler. An fl2va file does not fit here: it is for the package `h3`.

A "hybrid" is, by its authors, one file for both packages. It is chosen in each one apart:
`use_file` with `package="h3_ref"` and again with `package="h3"`, and it is not downloaded
twice. No hybrid was tested here: say so, and make one short clip first.

No LoRAs here yet.
