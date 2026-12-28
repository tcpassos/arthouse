# Video techniques in popular Civitai workflows, and a starting recipe for Wan 2.2

Research made on 13 December 2026 from 89 workflow graphs on 36 Civitai pages, read
for the techniques the community uses for speed, quality, smoothness and VRAM. Nothing
here was run on a GPU. The design that came out of it is in `video-design.md`; where
the two differ, the design is the later text.

A second pass checked this text against the graphs, ComfyUI v0.47.1 and the pod image.
Its corrections are listed first and have NOT been merged into the text below, so read
them together. The pod this was written for has a 48 GB GPU, with about 20 GB taken by
the chat LLM.

## Corrections from the check

| # | Recipe claim | What the evidence shows |
|---|---|---|
| W2 | Shift 8 on "051, 053-055, 066, 068" | 055 is shift 5: all 12 `ModelSamplingSD3` nodes, none linked. Shift 8 is on four pages (051, 053/054, 066, 068), not five, so the "8 on five pages" row in 2.1 is also off. Unlisted: 1309674 uses 6, 015/016 use 4, 017 uses 8, 011 uses 1. |
| W3 | Sage flag, "if the wheel is missing: not verified" | `comfy/ldm/modules/attention.py:28-38` at v0.47.1: with `--use-sage-attention` and no `sageattention` package, ComfyUI logs an error and calls `exit(-1)`. On the chat image (`INSTALL_SAGE=false`) the flag alone would stop ComfyUI from starting. |
| W4 | `ModelAttentionBackend` may offer Sage (2.6, open item) | It cannot. `comfy_extras/nodes_model_advanced.py:401-440` offers only "pytorch attention" and "comfy kitchen attention". The latter is quantized INT8 attention from the `comfy-kitchen==0.2.42` dependency, also available globally as `--use-ck-attention` (`cli_args.py:153`). It is a core, per-workflow alternative to Sage that needs no wheel. |
| W5 | NAG "needs KJNodes"; 045's NAG treated as a fork | Core has `NAGuidance` (`comfy_extras/nodes_nag.py`), and that is the node 045 carries, bypassed. However it patches `attn1_output_patch`, which `comfy/ldm/wan/model.py` never reads at v0.47.1 or master. So for Wan it likely does nothing except disable the cfg-1 shortcut and double the cost. The recipe's practical conclusion holds for Wan, but the stated reason is wrong. |
| W6 | torch.compile only via KJNodes or the wrapper | Core has `TorchCompileModel` (`comfy_extras/nodes_torch_compile.py`), backend `inductor` or `cudagraphs`. It clones the model with `disable_dynamic=True`, which turns dynamic VRAM off for that model. |
| W7 | fp16 accumulation: launch option "not checked" | It exists: `--fast fp16_accumulation` (`cli_args.py:197-203`). It is global, like the Sage flag. |
| W8 | SVI "common pattern (8 pages, identical values)" | Not identical. 055 uses overlap 17, 078 uses overlap 1, and 055, 063, 069 and 084 set `motion_latent_count` 0 on the first segment. 056 also stacks Pusa LoRAs at 0.5/0.6. |
| W9 | KJNodes versions "1.2.6 and 1.3.4 on other nodes; minimum for the SVI node not determined" | The SVI node itself is stamped 1.2.3 in 055 and 1.4.7 in 056. So 1.2.3 already contains `WanImageToVideoSVIPro`. |
| W10 | "uni_pc on 3 pages" | Four pages: 1663553, 1853617, 1939953 (wrapper `unipc`), 2198219. |
| W11 | Joiner (014) "drops the first frame of the second clip" | Both loaders have `skip_first_frames: 1`, so it drops the first frame of both clips. |
| W12 | 070 selects frames "-5:-1" | The value is "-5:-1,-1". |

Also found by the check and missing below: core has `EasyCache`/`LazyCache` (a step
cache), SeedVR2 nodes, `--reserve-vram` and `--vram-headroom`, and `WanImageToVideo`
has a `ref_pad_image` input worth trying on the extend seam; `TorchCompileModel` turns
dynamic VRAM off for the model it compiles; with `--disable-smart-memory` (the pod image up to 0.28.0) the pod's RAM
is a constraint as well as its VRAM.

---

## The recipe as first written

Sources: the five reader reports (`r-dasiwa.md`, `r-kijai-suite.md`, `r-svi-long.md`, `r-wan-native.md`, `r-ltx.md`), spot checks of the graphs with scripts in `a scratch folder` (`syn_inv.py`, `syn_chain.py`), `arch2/proposta-final.md` sections 2 and 7, `vidres/wan22.md`, and the pod image repo `/home/user/comfyui-docker` (read only). Nothing was run on a GPU. Note text inside the workflows was not used as guidance.

How to read the counts: 89 files come from **36 Civitai pages** (model ids): 24 with Wan content, 9 LTX, 3 "MiniMax H3" (082, 083, 085). A page counts as "active" when at least one of its files ships the technique on by default. Four files were not in any reader group: 052 (HunyuanVideo-Foley audio) and the three MiniMax H3 files, a different model family; I only inventoried their node types.

Limits that apply throughout:
- A graph cannot show launch flags, so "nobody relies on `--use-sage-attention`" means only "every graph that uses Sage carries its own node or loader setting".
- Six UmeAiRT files (pages 1309324, 1309369, 1824577) hide everything inside toolkit nodes; their techniques are toggles, marked "opaque" below.
- "Core" means the node carries `cnr_id: comfy-core` in at least one file. That proves it is core in the author's ComfyUI, not that it exists in the pod's v0.47.1. Those are marked **[pod]**.

## 1. Techniques across the set

Wan pages (24). "Off" means present but bypassed, muted, or behind a switch saved false.

| Technique | Buys | Pages active | Pack | Typical settings |
|---|---|---|---|---|
| Step-distillation LoRA or merged checkpoint, cfg 1 | speed | 23 (all but 1309674) | core `LoraLoaderModelOnly`; rgthree or wrapper loaders also used | strength 1 on high and low; 4 steps (2+2), 6 (3+3) or 8 (4+4); cfg 1 |
| High then low noise two-pass | quality | every Wan 2.2 14B generation graph | core `KSamplerAdvanced` x2, or `SamplerCustomAdvanced` + `SplitSigmas` | split at half the steps; euler with simple or beta; uni_pc on 3 pages |
| Shift above the template's 5 | quality (motion) | 5 = 045, 056, 057, 069, 070, 084, suite I2V; 8 = 051, 053-055, 066, 068; 9 = 063, 078; 7 = 049 | core `ModelSamplingSD3` | no consensus |
| SageAttention | speed | 11 explicit (+3 opaque UmeAiRT); off or set to "disabled" on 2 more; in the 25-file suite only 3 files have it on | KJNodes `PathchSageAttentionKJ` (5 pages), KJNodes `DiffusionModelLoaderKJ` widget (2), wrapper loader `attention_mode` (4) | `auto` most common; also `sageattn_qk_int8_pv_fp16_triton`, `..._fp16_cuda` |
| Core attention-backend node | speed | 1 (045) | core `ModelAttentionBackend` **[pod]** | "comfy kitchen attention"; what that backend does was not determined |
| fp16 accumulation | speed | 7 | KJNodes `ModelPatchTorchSettings` [true], `DiffusionModelLoaderKJ`, wrapper `base_precision fp16_fast` | on |
| torch.compile | speed | 5 (1309674, 1663553, 1681541, suite Fun and upscale files only, 051); off on 2 more | KJNodes `TorchCompileModelWanVideoV2`, wrapper `WanVideoTorchCompileSettings` | inductor, mode `default`, fullgraph false, dynamic false, transformer blocks only, cache limit 64 |
| Step cache (TeaCache) | speed | 1 (1309674, the only non-distilled page) | KJNodes `WanVideoTeaCacheKJ` | rel_l1 0.275, start 0.6, end 0.9. No MagCache or EasyCache anywhere |
| NAG (negative prompt at cfg 1) | quality | 7; off on 2 | KJNodes `WanVideoNAG` (3 pages), wrapper `WanVideoApplyNAG` (2), two ComfyUI-NAG forks (2) | scale 11, alpha 0.25, tau 2.37-2.5 (063 scale 5, 066 scale 30) |
| Real cfg on the first high-noise steps | quality (motion) | 2 | core samplers | 049: 2 steps on the high model without LoRA at cfg 3, then LoRA steps at cfg 1; 053/054: high pass cfg 2 |
| CFGZero*, SLG, Enhance-A-Video, RifleX | quality | 2 (1309674, 049); Enhance-A-Video also in the suite's refine files | KJNodes, wrapper | mostly tied to the non-distilled set |
| GGUF diffusion model | VRAM | 11 | ComfyUI-GGUF `UnetLoaderGGUF`, KJNodes `GGUFLoaderKJ` | Q2_K to Q8; Q4_K_S/M common |
| fp8 scaled safetensors | VRAM | the rest | core `UNETLoader` | Comfy-Org `wan2.2_i2v_*_14B_fp8_scaled` in 051, 056; Kijai `_KJ` builds in the suite and 049 |
| Block swap | VRAM | 3 (wrapper in suite and 051; `wanblockswap` pack on native in 015-017); off on 2 | WanVideoWrapper, wanblockswap | 15-25 blocks for generation, 30-40 for the refine pass |
| Tiled VAE decode | VRAM | 7 | core `VAEDecodeTiled`, wrapper decode | 512 / 64 / 64 / 8. Generation at 480p-class normally decodes untiled |
| VRAM purge nodes | VRAM | 5 | easy-use, layerstyle | between samplers, before decode, between upscale and RIFE |
| RIFE interpolation above x1 | smoothness | 7 (3 are opaque UmeAiRT); off on 6; x1 no-op on 1 | comfyui-frame-interpolation `RIFE VFI` (most), core `FrameInterpolate` (off, 045) | `rife49.pth` or `rife47.pth`, x2 (16 to 32 fps), ensemble true; x3-x4 on 3 pages |
| ESRGAN-class pixel upscale | quality | 9; off on 5 | core `UpscaleModelLoader` + `ImageUpscaleWithModel` | `RealESRGAN_x2plus.pth` straight x2 most common; Remacri x4 then downscale |
| Diffusion refine upscale | quality | 1 (suite 038-041, wrapper); SeedVR2 only as an option inside UmeAiRT's opaque node | WanVideoWrapper | low-noise T2V model, video-to-video, about 35% denoise, NAG, tiled VAE, block swap 40 |
| Colour match | quality | 3 against the input image or first frame (017, 048, 050); 1 across a join (014) | KJNodes `ColorMatch`; core `ColorTransfer` **[pod]** in 019, 084 | reinhard 0.5 or mkl |
| SVI 2 Pro chaining | long video | 10 active, 11 present | KJNodes `WanImageToVideoSVIPro` (8 pages); small packs for FLF variants | SVI LoRA pair at 1.0; length 81; motion_latent_count 1; see 2.3 |
| Cross-fade join | long video | all SVI pages | KJNodes `ImageBatchExtendWithOverlap` | overlap 5, `source`, `linear_blend` |
| Last-frame chaining in pixel space | long video | 2 (051 in-graph; 1719863 by saved frame plus Joiner) | core plus helpers | see 2.2 |

LTX pages (9), for the later package: cfg 1 on all 9; distilled checkpoint on 6, dev GGUF Q4_K_M plus distilled LoRA at 0.6 on 3; half-resolution first pass, `LTXVLatentUpsampler`, 3-4 step refine on 8; tiled decode on 7; `LTX2_NAG` on 2; `LTXVChunkFeedForward` on 2; Sage, RIFE: wired on some pages, active on none; torch.compile, caches, block swap: absent. Native 24/25 fps, single long pass, no segment chaining.

What the popular graphs leave on versus ship off:
- On by default almost everywhere: distillation at cfg 1, two-pass split, fp8 or GGUF weights.
- Split: Sage (on in long-video and low-VRAM graphs, off in the big suite's mainstream files), interpolation, upscale.
- Usually off or absent: torch.compile, caches, colour match, tiled decode at generation size.

Speed LoRA files seen on Wan 2.2 I2V (no two popular pages agree): Comfy-Org `wan2.2_i2v_lightx2v_4steps_lora_v1_{high,low}_noise` (present but bypassed in 070); `Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_lora_v1030_rank_64_bf16` with `Wan2.2-Lightning_I2V-A14B-4steps-lora_LOW_fp16` (056); `..._lightx2v_4step_1022` high (066); `..._260412_rank_256/64` (078, 084); the Wan 2.1 lightx2v rank64 LoRA reused on both 2.2 experts (049). Text encoder: `umt5_xxl_fp8_e4m3fn_scaled` in nearly every native graph. VAE: `wan_2.1_vae` for all 14B.

## 2. Recommended curated Wan 2.2 workflows

Common base: Comfy-Org `wan2.2_i2v_{high,low}_noise_14B_fp8_scaled`, `umt5_xxl_fp8_e4m3fn_scaled`, `wan_2.1_vae`, 16 fps, 81 frames per clip. With roughly 28 GB left beside the LLM (figure from `wan22.md`, unmeasured for Wan) GGUF and block swap are not needed at 480p-class; both are for 8-16 GB cards.

### 2.1 `image_to_video` (core only)

File 056 is the closest community graph: it uses exactly these core loaders, LoRA nodes, shift node, `CreateVideo` and `SaveVideo`.

Chain:
1. `LoadImage` -> resize to about 0.4 MP, multiple of 16 (core nodes **[pod]**, as the proposal says).
2. `UNETLoader` high and low (weight_dtype `default`) -> `LoraLoaderModelOnly` speed LoRA, strength 1 each -> `ModelSamplingSD3` shift 5 each.
3. `CLIPLoader` (type `wan`) -> `CLIPTextEncode` positive and negative -> `WanImageToVideo` (width, height, length 81).
4. `KSamplerAdvanced` high: add_noise enable, steps 4, cfg 1, euler / simple, start 0, end 2, return leftover noise enable. `KSamplerAdvanced` low: add_noise disable, start 2, end 10000, same seed.
5. `VAEDecode` -> `CreateVideo` 16 fps -> `SaveVideo`.

| Choice | Start value | Community spread | Status |
|---|---|---|---|
| Steps / split | 4 / 2 | 6 / 3 and 8 / 4 about as common | measure |
| Shift | 5 | 8 on five pages | measure together with steps |
| Speed LoRA | Comfy-Org v1 pair (already in the 38 GB set) | newer lightx2v 1022 / 1030 / 260412 on the long-video pages | measure |
| Sage | off in the graph until measured | 11 of 24 pages on | measure first |
| fp16 accumulation, torch.compile, TeaCache, NAG, tiled decode, block swap, GGUF | off | see section 1 | later or never |

Custom packs: none. The negative prompt has no effect at cfg 1 (the proposal already declares `negative: false`); NAG is what the community adds to get one back, and it needs KJNodes.

### 2.2 `extend` by last frame (core only)

Evidence is thin: 2 pages. 051 feeds the last decoded frame to a new I2V pass and concatenates with no correction, leaving a duplicated frame. Page 1719863 saves the last frame, and its Joiner drops the first frame of the second clip and colour-matches the second clip to the seam frame (reinhard, strength 0.5).

Chain: `LoadVideo` -> `GetVideoComponents` -> last frame with core `ImageFromBatch` (056 uses index -1 on the core node; **[pod]**) -> the 2.1 chain -> drop frame 0 of the new clip -> optional core `ColorTransfer` (reinhard_lab, 0.5, reference = seam frame; **[pod]**) -> concatenate -> `CreateVideo` 16 fps -> `SaveVideo`. Net 80 new frames per call, as the proposal assumes.

Custom packs: none. What is lost against SVI: motion does not carry across the seam (speed and direction restart from a still), and nothing anchors identity or colour, so drift accumulates. No page in the set hides a last-frame seam with a cross-fade.

### 2.3 `extend_svi` (needs KJNodes)

Common pattern (8 pages, identical values):
- Model patches: loader -> speed LoRA -> `SVI_v2_PRO_Wan2.2-I2V-A14B_{HIGH,LOW}_lora_rank_128_fp16` at 1.0 -> shift -> samplers.
- `WanImageToVideoSVIPro` [length 81, motion_latent_count 1]: `anchor_samples` = `VAEEncode` of the start image, the same latent for every segment; `prev_samples` = the low-noise sampler's output latent of the previous segment (no decode in between).
- Join: `ImageBatchExtendWithOverlap` overlap 5, `source`, `linear_blend`. So a segment adds 76 frames (4.75 s), not 80.
- No colour correction between segments on any page.

The proposal's bet that SVI works from re-encoded frames has precedent: 4 pages extend a loaded video that way. Checked in 056: the last 4 decoded frames are VAE-encoded as `prev_samples`, and the last frame is the anchor unless overridden. 070 selects frames "-5:-1"; 078 takes the anchor from a chosen frame of the source video. None of them re-reads a video that has been through three mp4 encodes, which is the plugin's case.

Two shapes to compare on the pod:

| Shape | Community support | Cost |
|---|---|---|
| Per call: load video, encode last 4 frames as `prev_samples`, anchor = frame 0 of the video, add one segment | 4 pages (anchor from frame 0 is my adaptation of 078, not seen exactly) | fits "repeat the call"; quality depends on re-encoding |
| Fixed graph of 2-3 segments with latent hand-off and one prompt per segment | 8 pages | fixed duration; the proposal's fallback |

Core alternative: none seen for the SVI node. The cross-fade could be replaced by a hard cut with core nodes, losing the blend, but KJNodes is required anyway.

### 2.4 `interpolate`

Community default is `RIFE VFI` from comfyui-frame-interpolation with `rife49.pth`, x2, ensemble true, saved at 32 fps. The core route exists: `FrameInterpolationModelLoader` + `FrameInterpolate` carry `cnr_id: comfy-core` in 077 and 083, with `rife_v4.26.safetensors` (and `film_net_fp16.safetensors` in 083), multiplier 2. All three files that have the core nodes ship them bypassed; UmeAiRT ships RIFE 4.26 x2 on. The pod README already lists `frame_interpolation` as a model folder.

Recommendation: core nodes, `rife_v4.26.safetensors`, x2, `CreateVideo` at 32 fps. This settles the proposal's "only if the file is safetensors" condition, provided the nodes exist in v0.47.1 **[pod]**. Lost against the custom pack: its ensemble option and the 4.7/4.9 checkpoints; whether that is visible is unmeasured. The entrypoint comment records that RIFE was where the process got killed under smart memory, so memory is the thing to watch.

### 2.5 `upscale`

Recommendation, all core: `LoadVideo` -> `GetVideoComponents` -> `UpscaleModelLoader` (`RealESRGAN_x2plus.pth`) -> `ImageUpscaleWithModel` -> `CreateVideo` at the source fps -> `SaveVideo`. Straight x2, no tiling, as in 018 and 049.

Order when both finishing steps run: upscale, then interpolate, on every page that chains the two. Extend comes before both, which the proposal's `fps` and `max_side` guards already enforce.

Not recommended yet:
- Low-noise refine pass (suite 038-041): wrapper only as shipped, uses the T2V low-noise model (a further 14.3 GB file), and one page uses it.
- SeedVR2: appears only inside UmeAiRT's opaque node; no SeedVR2 node name can be confirmed from this set, so the proposal's bet (4) stays open on that half.
- FlashVSR: wrapper only.

### 2.6 SageAttention: startup flag versus KJNodes node

| | `--use-sage-attention` | `PathchSageAttentionKJ` |
|---|---|---|
| Scope | global: every model that goes through ComfyUI's shared attention function, including the image models in the same pod | only the model wired through the node |
| Kernel choice | none | `auto` or a named variant; newer versions add an `allow_compile` widget |
| Toggle | restart ComfyUI | per workflow |
| Needs | nothing extra | KJNodes |
| If the wheel is missing | not verified | not verified; expect a run-time error |
| Community use | not observable | 5 Wan pages; 6 more through loader widgets (2 KJNodes loader, 4 wrapper) |

The scope row is my recollection of ComfyUI's attention code, not checked against v0.47.1. The practical point holds either way: the flag changes the existing image packages too, so it needs its own regression check on them; the node does not.

A third route may exist: core `ModelAttentionBackend` (045, 085). The values seen are "comfy kitchen attention" and "pytorch attention". If the pod's version of that node offers Sage, it gives per-workflow control with no custom pack; check `/object_info/ModelAttentionBackend` **[pod]**.

Two facts from the image repo that change the premise:
- `chat/Dockerfile:87` sets `INSTALL_SAGE=false`. The base image installs Sage at boot; the chat image, which is the one the plugin drives, does not unless the template overrides it.
- `entrypoint.sh:370` always started ComfyUI with `--disable-smart-memory` up to the 0.28.0 image. That affects model load and unload between the high and low pass and makes the published 4090D timings a poor predictor.

## 3. What to measure on the pod, in order

Each row: same seed, same image, time for first and second run, peak VRAM, and a side-by-side look.

1. **Baseline** (2.1 as written), LLM loaded, at about 0.4 MP and at 720p: total time, time spent swapping high and low, peak VRAM. Everything else is judged against this.
2. **Node facts**: `/object_info` for `ModelAttentionBackend`, `FrameInterpolate`, `FrameInterpolationModelLoader`, `ColorTransfer`, `ImageFromBatch` with a negative index. Cheap, and decides 2.2, 2.4 and 2.6.
3. **Sage on / off** with the wheel installed: KJNodes node `auto`, the flag, and the core node if it offers Sage. For the flag, also rerun one image package.
4. **Steps and shift**: 4 / 2 / shift 5 against 6 / 3 / shift 8. Watch motion amount; the 3-sampler and cfg-2 variants on 2 pages exist to restore motion.
5. **Speed LoRA version**: Comfy-Org v1 against a newer lightx2v pair.
6. **Extend seam**: last frame with and without drop-first-frame and `ColorTransfer`; then SVI per call from re-encoded frames against SVI with latent hand-off in a fixed 3-segment graph. Judge the seam, and drift after three segments.
7. **Interpolate**: core RIFE 4.26 x2 on 81 and 241 frames: time, RAM, VRAM, artefacts.
8. **Upscale**: RealESRGAN x2 on the same clips: time and RAM, then upscale followed by interpolate.
9. **fp16 accumulation** on / off (needs KJNodes, or a launch option if v0.47.1 has one; not checked).
10. **720p headroom**: only if step 1 runs out of memory: tiled decode, then GGUF or block swap.
11. **torch.compile**: last. Five pages use it, mostly on heavy or non-distilled graphs; the image has no C compiler installed (apt list in `Dockerfile:34-35`), which compile backends normally need. Measure compile time on the first run and whether a new resolution recompiles.
12. **NAG**: only if a working negative prompt is wanted.

## 4. Declared inputs versus fixed

| Workflow | Declared | Fixed in the graph |
|---|---|---|
| `image_to_video` | `image`, prompt, seed, `seconds` (1-5) | models, LoRAs and strengths, steps, split, cfg, sampler, scheduler, shift, resolution rule, fps, attention patch |
| `extend`, `extend_svi` | `video`, prompt, seed, `add_seconds` | the above plus overlap, blend mode, colour transfer, SVI LoRA strength, motion_latent_count, anchor rule |
| `interpolate` | `video` | model, multiplier x2, output fps |
| `upscale` | `video` | model, factor x2 |

Nothing in the set argues for more. The community exposes steps, shift, LoRA stacks and toggles because those graphs are for people tuning by hand. If measurement 4 shows a real trade between speed and motion, that is the one candidate for a later input; default is to pick one and fix it. Per-segment prompts, which every SVI page has, are already covered by one prompt per call.

For `extend_svi`, `add_seconds` should either be fixed or documented as 76 frames per call, because of the 5-frame overlap.

## 5. Implications for the pod image and the comfyforge config

| Slice | Custom packs | Files | Flags |
|---|---|---|---|
| 1: `image_to_video`, `extend` | none | the six Wan files, about 38.0 GB (`wan22.md`) | none added |
| 2: `interpolate`, `upscale` | none if the core nodes exist **[pod]**; otherwise comfyui-frame-interpolation | `rife_v4.26.safetensors` in `models/frame_interpolation`, `RealESRGAN_x2plus.pth` in `models/upscale_models`; sizes and download sources not checked | none |
| 2: `extend_svi` | ComfyUI-KJNodes, pinned to a ref verified to contain `WanImageToVideoSVIPro` and `ImageBatchExtendWithOverlap` (the files record KJNodes 1.2.6 and 1.3.4 on other nodes; the minimum version for the SVI node was not determined) | the two SVI LoRAs; size and source not checked | none |
| If Sage is adopted | KJNodes for the node route, none for the flag or core-node route | Sage wheel at boot | `INSTALL_SAGE=true` on the chat template; `--use-sage-attention` only after the image packages pass with it |

Further points:
- Volume: `wan22.md` found that 38 GB does not fit the 60 GB volume next to the LLM (about 18 GB) and the image models (about 19 GB). The proposal's example still says `volume_gb: 60`. One of the two has to change.
- Not needed on this pod, going by the set: WanVideoWrapper, ComfyUI-GGUF, VideoHelperSuite (core `CreateVideo` / `SaveVideo` are enough, as 056 shows), rgthree, easy-use, any NAG pack.
- torch.compile would need a compiler added to the image; do not add it before measurement 11.
- Extra ComfyUI arguments already pass through the entrypoint (`"$@"`), so a flag is a template change, not an image change.
- For LTX later: KJNodes covers most of what the community adds (chunked feed-forward, NAG, preview override, audio/video VAE loader); the two-stage chain itself is core.

## 6. Open uncertainties

- Every **[pod]** item: whether nodes that are core in the authors' ComfyUI exist in v0.47.1.
- What "comfy kitchen attention" is and whether `ModelAttentionBackend` can select Sage.
- The flag's exact scope in v0.47.1.
- No timing or VRAM number exists for this pod; the only published figure is the template's 4090D note in `wan22.md`.
- Popularity is counted over pages, not downloads; the set does not say which page is most used.
- 068's and 078's switch states and the UmeAiRT toggles are taken from the readers' reports, not re-derived.
