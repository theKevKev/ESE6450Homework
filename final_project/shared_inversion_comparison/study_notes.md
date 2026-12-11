# Shared-inversion experiment and exam notes

## What the assignment asks

The project compares DDIM, Direct Inversion, and two ControlNet conditions on text-guided image edits. It specifies Stable Diffusion v1.4 for the baselines, one human-pose condition and one additional condition, and three scores. SSIM and LPIPS compare the source with the edited image outside the edit mask. CLIP compares the entire edited image with the target prompt. The report and a reproducible source ZIP are required for credit. The exam tests your ability to explain and implement the methods. [Assignment](../final-project-dgm26.pdf)

## What stayed fixed in this comparison

We picked twelve natural PIE-Bench human images before generating results. Four ask for a color change, four for an object replacement, and four for an object addition. Every image produced a detectable OpenPose skeleton. The edits can plausibly keep the source pose. The source crop, target text, latent, verified Stable Diffusion v1.4 backbone weights, 20-step DDIM grid, and guidance scale of 7.5 are shared. Each method receives a copy of the final latent from one source-prompt inversion. The pose map and MiDaS depth map are extracted once from the original photo. [Run settings](README.md)

| Branch | What changes during denoising |
|---|---|
| DDIM + Prompt-to-Prompt | A source-prompt branch donates selected attention to the target branch. |
| Direct Inversion + Prompt-to-Prompt | The same P2P controller is used. The source branch receives a latent correction at each step, so its attention is computed from a more faithful trajectory. |
| Pose ControlNet | The target-prompt U-Net receives feature residuals from the source skeleton. |
| Depth ControlNet | The target-prompt U-Net receives feature residuals from the source depth map. |
| Target text only | The same depth pipeline runs with its feature residuals set to zero. This is a diagnostic control. |

## What the 12 pairs showed

| Method | Outside-mask SSIM ↑ | Outside-mask LPIPS ↓ | Target CLIP ↑ |
|---|---:|---:|---:|
| DDIM + P2P | 0.7355 | 0.2149 | 23.09 |
| Direct Inversion + P2P | **0.8702** | **0.0496** | 22.89 |
| Pose ControlNet | 0.7331 | 0.2390 | 24.29 |
| Depth ControlNet | 0.7489 | 0.1866 | 23.23 |
| Target text only | 0.7235 | 0.2380 | **24.72** |

- **Direct Inversion consistently improved preservation.** It improved SSIM and LPIPS on 12 of 12 images compared with DDIM + P2P. Target CLIP improved on 7 of 12 images, while its mean fell by 0.21. Preservation and target similarity can move independently.
- **Depth improved preservation in the cleanest ControlNet comparison.** Against the zero-residual branch, depth improved each preservation metric on 9 of 12 images. The mean improvement was 0.0254 SSIM and a 0.0515 reduction in LPIPS, with a 1.49 decline in mean CLIP.
- **Pose helped on some edits.** Compared with zero residuals, it improved SSIM on 10 of 12 and LPIPS on 8 of 12, with nearly the same mean LPIPS. It raised mean CLIP on the four addition cases from 23.93 to 25.34. Across all 12, mean CLIP fell by 0.43. The category results are descriptive because each category has four examples.

[Per-image measurements](metrics.csv) · [Paired-effects plot](../report/figures/paired_effects.pdf) · [Paired statistics](paired_effects.csv)

## Read two examples

- **White dress to red dress.** The depth branch had the highest CLIP (22.48) on this example. It painted the hat red and kept the dress white. The text-only branch produced a red dress while turning the woman toward the camera. Direct Inversion kept the original layout and turned the dress pink. This case exposes both an attribute-binding failure and a preservation trade-off. [Comparison panel](../report/figures/comparison-622000000001.jpg)
- **Folding chair to blue rock.** The depth branch scored highest for CLIP (26.82), but the chair remained and the clothing turned blue. The pose branch kept the seated posture and drew a rock-like seat with weaker color adherence. The depth signal includes the original chair's geometry, which suggests a reason it could resist the requested replacement. [Comparison panel](../report/figures/comparison-122000000007.jpg)

The experiment uses selected human images, so the means describe this cohort. The stable results within each pipeline support the paired conclusions. Comparisons between the P2P and ControlNet families also include differences in inference implementations. These are reference runs. The independent `part_one.py` check validates a single step, and the course asks you to write and explain your own core implementation.

## Questions worth practicing

1. **Why can edits diverge from the same starting latent?** A DDIM step is determined by the current latent and the predicted noise. Different attention or ControlNet residuals change that prediction. The next latent changes, so the difference can compound.
2. **How does correcting the source affect the target?** The correction moves the source latent back to the stored inversion trajectory. On subsequent steps the source branch supplies attention from that trajectory to the target branch.
3. **Where do ControlNet outputs go?** The control branch produces feature residuals at several resolutions and at the middle block. The decoder combines its current features with the encoder skip features after adding those residuals. The spatial map stays fixed while the latent and timestep change.
4. **Why keep the zero-residual comparison?** Pose or depth versus zero tests the effect of that residual within the same inference pipeline. Direct Inversion versus DDIM + P2P tests the source-latent correction with the P2P controller held fixed.
5. **Why inspect the images after scoring?** A faithful reconstruction can score well outside the mask and still miss the requested change. Whole-image CLIP can respond strongly to words describing the unchanged subject and scene.
