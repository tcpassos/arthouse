# Other files for MiniMax H3 from references

`use_file` takes another H3 build made for reference pictures (its name says ref2va) from
`diffusion_models`. One with a turbo merged in needs `speed_lora` 0, with its page's steps
and sampler. An fl2va file does not fit here: it is for the package `h3`.

A "hybrid" is, by its authors, one file for both packages. It is chosen in each one apart:
`use_file` with `package="h3_ref"` and again with `package="h3"`, and it is not downloaded
twice. One was tested here, `10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors` (22.9 GB,
Hugging Face `TenStrip/10Eros-Max`, licences of MiniMax H3, LTX 2.3 and Krea 2: see its page), with `speed_lora` 0, `sampler` `lcm` and 8 steps: the
people, clothes and place stayed as in the pictures, 4 of 4 clips of 5 seconds, with harder
shadows than the package's own file. For any other hybrid, make one short clip first.

No LoRAs here yet.
