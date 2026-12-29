# Atelier SixView for ComfyUI

Build a 3D character from one turnaround sheet. The top row defines the shape. The bottom row supplies the colors. The workflow saves a gray GLB first so you can inspect the geometry separately from the painted model.

**Experimental release.** The most useful contributions right now are fixes for seams, side alignment, face detail and memory use. The graph and node labels are primarily in French. This guide includes the controls in English.

## Prepare one sheet

| Row | Left | Middle | Right |
| --- | --- | --- | --- |
| 1 · Gray clay | Front | Profile | Back |
| 2 · Color | Front | Profile | Back |

Use the same character, proportions, stance and viewing direction in both rows. Keep the entire figure visible, including the feet and any equipment. Leave clear space between silhouettes on a plain background. Avoid captions, borders, strong ground shadows and wireframes. The gray row must be neutral and the color row must have enough color to distinguish it.

Start with a right-facing profile. For a left-facing one, turn on **MON PROFIL REGARDE À GAUCHE ?**. The splitter uses connected shapes, color differences and relative width. It can misread touching limbs, detached equipment, an unusually wide profile or muted colors.

## Install

1. Use [ComfyUI](https://github.com/Comfy-Org/ComfyUI) with native Pixal3D multiview conditioning, TRELLIS.2 shape decoding, 3D mesh, rendering, texture baking and Qwen Image Edit nodes. The source machine used ComfyUI 0.49.1, frontend 1.61.21, Python 3.13.12 and PyTorch 2.12.1+cu130. These are reference versions, not minimum requirements.
2. Download this repository as a ZIP and extract it under `ComfyUI/custom_nodes/`. Check that `__init__.py` and `planche.py` sit directly inside the extracted folder. Avoid an extra nested folder. If you have older Atelier Projection or Pixal3D Outils nodes, check for duplicate node IDs before loading both.
3. With the Python environment used by ComfyUI active, run `python -m pip install -r requirements.txt` from this folder if NumPy or SciPy is missing. Keep your existing ComfyUI and PyTorch installation.
4. Put the eight weights below in the indicated folders under `ComfyUI/models/`. They occupy about 39.4 GB on disk together. This is separate from working memory, temporary files and outputs. No minimum GPU memory has been established.
5. Restart ComfyUI and drag [Atelier-SixView.json](Atelier-SixView.json) onto the canvas. Choose your own PNG in **TA PLANCHE**. The default name is a placeholder. No input artwork, generated characters or model weights are bundled.

## Model files

These links open the upstream file pages. Review each model's terms before use. If you use subfolders, select the corresponding entries in the loaders after importing.

| Folder | File |
| --- | --- |
| diffusion_models | [pixal3d_multiview_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/Pixal3D/blob/main/diffusion_models/pixal3d_multiview_int8_convrot.safetensors) |
| vae | [trellis_2_shape_vae_bf16.safetensors](https://huggingface.co/Comfy-Org/Pixal3D/blob/main/vae/trellis_2_shape_vae_bf16.safetensors) |
| clip_vision | [dino_v3_L_naf_fp32.safetensors](https://huggingface.co/Comfy-Org/Pixal3D/blob/main/clip_vision/dino_v3_L_naf_fp32.safetensors) |
| background_removal | [birefnet.safetensors](https://huggingface.co/Comfy-Org/BiRefNet/blob/main/background_removal/birefnet.safetensors) |
| diffusion_models | [qwen_image_edit_2511_fp8mixed.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-Edit/blob/main/split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors) |
| text_encoders | [qwen_2.5_vl_7b_fp8_scaled.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image/blob/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors) |
| vae | [qwen_image_vae.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image/blob/main/split_files/vae/qwen_image_vae.safetensors) |
| loras | [Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/blob/main/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors) |

## Run and inspect

1. Leave the color reference option on. If an asymmetric item is completely hidden in the side view, enable **UN ÉQUIPEMENT CACHÉ** and describe it in English in **LEQUEL ?**. Otherwise leave it off.
2. Queue a single run. Inspect the first split preview. Cancel and fix the input if the order or crops are wrong.
3. Check `output/3d/Detail-max-forme*.glb` for silhouette or perspective issues. Correct the references before trying to fix these in the texture.
4. The painting passes cover the initial texture, seam repair and head refinement. Inspect `output/3d/Detail-max-texture*.glb` from both sides. A finished gray export alone does not mean texturing has completed.

| Setting | Default | What to try |
| --- | --- | --- |
| 5021 · Head height | 0.17 | Adjust the head crop for stylized proportions. |
| 5038 · Base paint | 1.0 | Check color transfer before changing later passes. |
| 5042 · Seam repair | 0.5 | Change in small increments and compare side views. |
| 5051 · Head detail | 0.6 | Reduce if facial identity drifts. |

The default graph is heavy. Shape refinement uses 2048 resolution, the mesh before UV unwrapping targets 500,000 faces and texture processing uses 4096 resolution. For memory issues, try a lower mesh target and reduce related texture resolutions together. Make a copy before experimenting. Expect to retopologize and rig separately for animation.

## Help improve it

Run `python check.py` in the same environment for a CPU check of links, node registrations and synthetic sheet crops. Optionally add `--models "/path/to/ComfyUI/models"` to check weight filenames. These checks do not run inference or measure quality.

Open an issue for reproducible failures or send a pull request. See [CONTRIBUTING.md](CONTRIBUTING.md) for a comparison procedure. The five local node classes are in [__init__.py](__init__.py). The sheet splitter is in [planche.py](planche.py).

## Credits and license

This workflow combines [Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D), TRELLIS.2 shape processing, BiRefNet and Qwen Image Edit with a LightX2V LoRA and ComfyUI's native rendering and baking nodes. The project workflow, custom code, tests and documentation are available under the [MIT License](LICENSE). Third-party software, model weights and input artwork retain their own terms.
