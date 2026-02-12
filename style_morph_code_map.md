# Style Morph Code Map (flux2.c)

This maps the current img2img and latent pathways for the 2D style-morph work.

## 1) Img2img execution path

- Entry (image input): `flux_img2img(...)` in `flux.c:926`
- Input image preprocessing (resize for attention budget): `flux.c:956`
- Image to latent encode: `flux.c:982`
- Shared latent img2img path: `flux_img2img_latent(...)` in `flux.c:773`
- Text encode: `flux.c:823`
- Transformer sampling with reference latent:
  - distilled: `flux_sample_euler_with_refs(...)` call at `flux.c:881`
  - base/CFG: `flux_sample_euler_cfg_with_refs(...)` call at `flux.c:891`
- Decode latent to output image: `flux.c:914`

## 2) Where reference latent is injected

- Injection happens inside sampler calls via:
  - `flux_transformer_forward_with_refs(...)` in `flux_sample.c:342`
  - `flux_transformer_forward_with_refs(...)` in CFG path at `flux_sample.c:575`
- Reference is passed as latent + `(ref_h, ref_w)` + `t_offset` (RoPE offset).
- Current single-reference offset is `t_offset = 10` in `flux.c:876`.

## 3) Latent representation

- Latent channels constant: `FLUX_LATENT_CHANNELS = 128` in `flux.h:29`.
- Public encode API: `flux_encode_image(...)` in `flux.c:1274` and declared in `flux.h:279`.
- Public decode API: `flux_decode_latent(...)` in `flux.c:1290` and declared in `flux.h:285`.
- Layout is float32 NCHW, effectively `[1, 128, H/16, W/16]` for VAE paths.

## 4) Strength / denoise controls in current code

- There is no explicit img2img "strength" field in `flux_params` yet.
- Current img2img uses in-context conditioning with:
  - target initialized from pure noise: `flux.c:871`
  - reference latent provided separately: `flux.c:875`
- Denoising behavior is currently controlled by:
  - `num_steps` and schedule selection (`flux_selected_schedule(...)` at `flux.c:868`)
  - CFG guidance for base models (`flux.c:821` and sampler calls)

## 5) Existing external latent/noise debug hook

- `flux_img2img_debug_py(...)` in `flux.c:1315` loads:
  - `/tmp/py_noise.bin`
  - `/tmp/py_ref_latent.bin`
  - `/tmp/py_text_emb.bin`
- It then runs `flux_sample_euler_with_refs(...)` directly (`flux.c:1392`).
- This proved an external latent path was already viable; the new public API formalizes it.

## 6) New public API added for phase 1

- Declaration: `flux_img2img_latent(...)` in `flux.h:156`
- Implementation: `flux.c:773`
- Existing `flux_img2img(...)` now routes through this latent path after VAE encode (`flux.c:1010`).
- This gives a single shared sampling/decode pathway for:
  - normal img2img (image -> latent -> generate)
  - external latent img2img (precomputed latent -> generate)

## 7) Latent persistence and CLI wiring

- Latent file helpers:
  - `flux_save_latent(...)` in `flux.c` (declared in `flux.h`)
  - `flux_load_latent(...)` in `flux.c` (declared in `flux.h`)
- CLI flags in `main.c`:
  - `--encode-latent PATH`: encode first `--input` image and exit
  - `--input-latent PATH`: run img2img from a saved latent file

## 8) 5-anchor morph implementation (MVP)

- Weight function:
  - `flux_compute_style_morph_weights(...)` in `flux.c` (declared in `flux.h`)
  - Implements center+corners weighting from normalized `(x,y)` and `beta`.
- Latent mixer:
  - `flux_mix_style_latents(...)` in `flux.c` (declared in `flux.h`)
  - Mixes 5 latent tensors into a single `Lmix` buffer.
- Daemon mode:
  - `main.c` option `--morph-daemon` with 5 anchor latent paths.
  - Command protocol over stdin:
    - `preview <x> <y> <seed> <output_png>`
    - `render <x> <y> <seed> <output_png>`
    - `weights <x> <y>`
    - `prompt <text>`
    - `quit`

## 9) End-to-end random walk driver

- Script: `scripts/morph_random_walk.py`
- Responsibilities:
  - ensure/create anchor latent files (`--*-image` or `--*-latent`)
    - image anchors are encoded at a shared size (`--anchor-width/--anchor-height`)
  - launch daemon
  - generate random-walk coordinates
  - request preview/render frames
  - optionally compile MP4 via ffmpeg
