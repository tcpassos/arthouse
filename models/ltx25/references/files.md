# Other files for LTX 2.5

## LoRAs
A LoRA made for LTX 2.5 (its page names "LTXV 2.5") goes on with `loras`;
LTX-2 and LTX-2.3 ones do not fit.

## Another checkpoint
`use_file` takes another LTX 2.5 transformer from `diffusion_models`: a distilled
one (int8, fp8, bf16) runs as the package's own; a `.gguf` needs city96's
ComfyUI-GGUF node. A "dev" file needs `speed_lora` 1 (Lightricks' distilled LoRA;
`use_file` sets it when the name or page says dev): if
`ltx-2.5-22b-distilled-lora-450-bf16.safetensors` is not in `loras`, tell the person
it is 8.9 GB and, if they agree, install it with `install_file` (kind `lora`) from
`https://huggingface.co/Lightricks/LTX-2.5/resolve/main/loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors`.
Without it a dev file comes out smeared. INT4, W4A8 and all-in-one files don't fit.
