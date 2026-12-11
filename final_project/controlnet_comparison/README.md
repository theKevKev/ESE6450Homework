# Matched PIE-Bench reference comparison

The pilot uses three natural human images with a detectable body pose. The target prompts ask for a red dress, a phone in place of a camera, and a coat with a dress. Each method sees the same source images and target prompts.

| Method | Image initialization | Control |
| --- | --- | --- |
| DDIM + Prompt-to-Prompt | DDIM inversion | Prompt-to-Prompt attention |
| Direct Inversion + Prompt-to-Prompt | DDIM inversion | Prompt-to-Prompt attention and a source-latent correction |
| DDIM + pose ControlNet | Source latent with added noise | OpenPose body skeleton |
| DDIM + depth ControlNet | Source latent with added noise | MiDaS DPT-Hybrid relative depth |

All four use Stable Diffusion v1.4, 512-pixel images, 12 denoising steps, classifier-free guidance 7.5, and seed 1234. Inference uses half precision on the Mac's MPS backend. The ControlNets use the published v1.5 pose and depth checkpoints with the shared v1.4 backbone. They use image-to-image strength 0.75 on a 16-step grid, leaving 12 active steps, and control weight 1.0. The Prompt-to-Prompt baselines use their reference 12-step grid and attention settings. This compares the complete editing pipelines, including their different initialization.

## Reproduction

From `final_project/PnPInversion`, run the stages with two Python environments. The reference environment uses Diffusers 0.10.0 and the project's metric dependencies. The ControlNet environment uses Diffusers 0.32.2, Transformers 4.48.3, Hugging Face Hub 0.28.1, ControlNet Aux 0.0.10, and PyTorch with torchvision. `python-controlnet` and `python-reference` below stand for the corresponding interpreters.

```bash
python-controlnet -m kevin_implementations.controlnet_reference prepare --run ../controlnet_comparison
python-controlnet -m kevin_implementations.controlnet_reference generate --run ../controlnet_comparison --modality pose --device mps
python-controlnet -m kevin_implementations.controlnet_reference generate --run ../controlnet_comparison --modality depth --device mps
python-reference run_editing_p2p.py --data_path ../controlnet_comparison/cohort --output_path ../controlnet_comparison --edit_method_list ddim+p2p directinversion+p2p --num-ddim-steps 12 --fp16
python-reference -m kevin_implementations.controlnet_reference compare --run ../controlnet_comparison
```

The comparison writes per-image scores, method means, and one panel per matched image. SSIM and LPIPS use the region outside the edit mask. CLIP compares the whole edit with the entire target prompt. Inspect the panels when judging whether the requested detail actually changed.
