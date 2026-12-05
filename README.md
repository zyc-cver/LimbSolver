# LimbSolver

**When Left Looks Right: A Plug-and-Play Solver to Correct Limb-Swapping Errors in Monocular Human Motion Capture**

**Accepted at AAAI 2027**

[Yongchang Zhang](https://openreview.net/profile?id=~Yongchang_zhang1)<sup>&#42;</sup>, [Yun Ouyang](https://openreview.net/profile?id=~Yun_Ouyang1)<sup>&#42;</sup>, [Bing Bai](https://openreview.net/profile?id=~Bing_Bai5), [Zhaowen Lin](https://openreview.net/profile?id=~Zhaowen_Lin1), [Haiyang Zhang](https://openreview.net/profile?id=~Haiyang_Zhang2), [Anlong Ming](https://openreview.net/profile?id=~Anlong_Ming1)<sup>†</sup>

Beijing Key Laboratory of Internet of Things and Intelligent Computing, Beijing University of Posts and Telecommunications

<sup>&#42;</sup> Equal contribution · <sup>†</sup> Corresponding author

[Project Page](https://zyc-cver.github.io/LimbSolver/) · [Paper](https://zyc-cver.github.io/LimbSolver/assets/paper.pdf) · [Demo](https://zyc-cver.github.io/LimbSolver/#demo) · [Citation](#citation)

LimbSolver corrects left–right limb swaps in monocular human motion capture by keeping alternative 2D keypoint hypotheses and choosing a temporally consistent correction. This release integrates LimbSolver into the pretrained GVHMR pipeline and uses its existing checkpoints at inference time.

## Installation

The included dependency pins target Linux x86-64, Python 3.10, and an NVIDIA GPU with CUDA 12.1 support.

```bash
git clone https://github.com/zyc-cver/LimbSolver.git
cd LimbSolver
conda create -y -n gvhmr python=3.10
conda activate gvhmr
pip install -r requirements.txt
pip install -e .
```

Follow the [installation guide](docs/INSTALL.md) to download the official GVHMR, HMR2, ViTPose, and YOLO checkpoints and obtain SMPL/SMPL-X from their respective providers. Place these assets under `inputs/checkpoints/`. If you already have a GVHMR checkout, you can reuse its `inputs` directory through a symbolic link. The release contains code and test clips.

## Run the included test videos

The bundled clips are [0189](videos/0189.mp4), [028](videos/028.mp4), and [0033](videos/0033.mp4). The example below runs combined arm and leg correction in static-camera mode.

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.demo.extract_feature \
  --video videos/0189.mp4 \
  --output_root outputs/wild \
  --static_cam true \
  --refine-joints limbs \
  --skip_render
```

Change `--video` to run another clip. Omit `--skip_render` to render the motion. Use `--static_cam false` for a moving camera with SimpleVO, or add `--use_dpvo` after installing DPVO. The `--refine-joints` options are `arms`, `legs`, and `limbs`.

To run all three clips with automatic bounding boxes:

```bash
python tools/demo/demo_folder_topk.py \
  --folder videos \
  --output-root outputs/wild_batch \
  --gpu 0 \
  --bbox-mode auto \
  --refine-joints limbs
```

Add `--dry-run` to check clip discovery and the planned commands before running GPU inference.

### Key outputs

With `--refine-joints limbs`, each video gets its own directory in the selected output root.

| File | Contents |
| --- | --- |
| `hmr4d_results.pt` | GVHMR baseline reconstruction |
| `hmr4d_results_refine_stage2_top1_limbs.pt` | Reconstruction from the first-ranked 2D correction |
| `hmr4d_results_refine_limbs.pt` | Final LimbSolver reconstruction |
| `preprocess/refine_vitpose_limbs.pt` | Refined 2D pose hypotheses |
| `topk_motion_limbs/topk_motion_candidate_features.csv` | Candidate motion costs |
| `topk_motion_limbs/topk_motion_segment_choices.csv` | Selected corrections by segment |

## Acknowledgments and license

We thank the [GVHMR team](https://github.com/zju3dv/GVHMR) for releasing the SIGGRAPH Asia 2024 implementation and pretrained checkpoints that this codebase builds on. We thank the [ViTPose team](https://github.com/ViTAE-Transformer/ViTPose) for the 2D pose estimator and the [4D-Humans team](https://github.com/shubham-goel/4D-Humans) for HMR 2.0. We also thank the [WHAM](https://github.com/yohanshin/WHAM) and [GENMO](https://research.nvidia.com/labs/dair/genmo/) teams for making their motion capture methods available for evaluation.

This derivative retains the [GVHMR license](LICENSE) for educational, research, and non-profit use. Follow the terms for all separately downloaded checkpoints and body models.

## Citation

Please cite LimbSolver when using this release.

```bibtex
@inproceedings{limbsolver2027,
  title = {When Left Looks Right: A Plug-and-Play Solver to Correct Limb-Swapping Errors in Monocular Human Motion Capture},
  author = {Zhang, Yongchang and Ouyang, Yun and Bai, Bing and Lin, Zhaowen and Zhang, Haiyang and Ming, Anlong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
