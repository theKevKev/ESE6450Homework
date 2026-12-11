# Shared-inversion PIE-Bench experiment

The cohort contains 12 natural human images, with four examples each of color change, object replacement, and object addition. The prompts were selected for compatibility with the source pose. Each selected image passed OpenPose detection before generation. The image IDs, prompts, masks, and source paths are in `cohort/mapping_file.json`.

Every method uses the same 512-pixel source crop, target prompt, Stable Diffusion v1.4 frozen backbone, 20 DDIM steps, and guidance scale 7.5. One source-prompt inversion supplies the saved trajectory for each case. The DDIM and Direct Inversion baselines both use the same Prompt-to-Prompt settings. The ControlNet branches load the exact same terminal latent and use the original source pose or relative depth. A fifth, diagnostic branch sets the depth ControlNet's residual scale to zero while keeping its sampler and initialization. The backbone weight fingerprints and DDIM grid are checked at loading and recorded in `shared_setup.json`.

The experiment uses the released P2P code and pretrained Diffusers ControlNet pipelines. The original pose and depth ControlNet checkpoints were designed for v1.5 and are attached here to the common v1.4 backbone. The reference and ControlNet runners use different Diffusers releases.

## Reproduction

Run these commands from `final_project/PnPInversion`. Use the environment versions in [the pilot README](../controlnet_comparison/README.md). Set `USE_FLAX=0` and `USE_TF=0` for both environments. Use `--device cuda` on a CUDA runtime.

```bash
python-controlnet -m kevin_implementations.controlnet_reference prepare \
  --run ../shared_inversion_comparison \
  --image-ids 622000000001 622000000002 622000000003 622000000004 \
    122000000002 122000000003 122000000005 122000000007 \
    222000000001 222000000003 222000000004 222000000005

python-reference -m kevin_implementations.shared_inversion_reference baselines --run ../shared_inversion_comparison
python-controlnet -m kevin_implementations.shared_inversion_reference pose --run ../shared_inversion_comparison
python-controlnet -m kevin_implementations.shared_inversion_reference depth --run ../shared_inversion_comparison
python-controlnet -m kevin_implementations.shared_inversion_reference zero --run ../shared_inversion_comparison
python-reference -m kevin_implementations.shared_inversion_reference compare --run ../shared_inversion_comparison
python-reference -m kevin_implementations.summarize_shared_inversion --run ../shared_inversion_comparison
```

The evaluator scores the intersection of completed outputs. Compare background SSIM and LPIPS outside the provided edit mask, and whole-image CLIP similarity to the target prompt. The paired-effects plot shows every image as a dot and the mean as a diamond. Use the source and comparison panels to tell whether the specific requested edit succeeded.
