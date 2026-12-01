# Reducing Rank Reversals in Super-Resolution Evaluation via Reference Alignment with JPEG Quantization Intervals

This repository accompanies the TCSVT manuscript by Hongxi Ke and QingE Wu.
It includes a standalone alignment estimator and the frozen source-level records
needed to recompute the reported geometry and ranking statistics, regenerate the
seven LaTeX tables, and draw the four vector figures.

## Recompute the paper results

Run from the repository root. Python 3.11.9 and the pinned packages in
`requirements.txt` were used to verify this release.

```sh
python -m pip install -r requirements.txt
python reproduce.py --output results
python make_tables.py results tables
python make_figures.py results --output figures
python -m estimator example --output example_output
```

The recount uses NumPy on a CPU and runs without dataset downloads, model
downloads, or a GPU. The table generator uses the Python standard library.
Matplotlib is needed for figures. The estimator example also uses OpenCV,
Pillow, SciPy, and jpeglib. It generates a synthetic scene, injects a 2-HR-pixel
translation over a locally deformed reference, and checks recovery in both RGB
and JPEG bitstream modes. The example inputs and decisions are written to
`example_output/`.

### Headline checks

| Frozen test | Expected result |
| --- | --- |
| YouTube UGC, deformation plus 2-HR-pixel shift | 8/2376 versus 219/2376 strict SHAFE reversals for interval versus rigid. Difference −8.88 pp, 95% CI [−11.53, −6.36]. |
| CLIC 2020, same intervention | 8/2400 versus 275/2400 strict SHAFE reversals. Difference −11.13 pp, 95% CI [−14.50, −8.04]. |
| CLIC Q40, RGB versus reconstructed bitstream | Both coefficient inputs yield 8 versus 275 strict reversals. |
| CLIC Q20 versus Q80 | The matched interval-minus-point recovery gain is 38.75 pp larger at Q20 with either coefficient input. |
| CLIC, 768-HR-pixel deformation diameter | 0/400 interval recoveries, 96/100 zero-shift false corrections, and 102 more strict reversals than the fixed reference among 2400 shifted pairs. |

The two primary comparisons pass the frozen geometry and ranking criteria.
The secondary interval-versus-point recovery criterion passes on UGC. The
coefficient-source and deformation-diameter tests reuse the 100 CLIC images.
Each independent unit is one video or image source. Directions and model pairs
remain paired within each source during bootstrap sampling.

## Run the alignment estimator on a controlled pair

```sh
python -m estimator fit --lr example_output/lr_rgb.png --reference example_output/hr_deformed_shifted.npy --quality 40
python -m estimator fit --lr example_output/lr_q40.jpg --reference example_output/hr_deformed_shifted.npy --coefficient-source bitstream --quality 40
```

The estimator expects a 128 × 128 LR anchor and a 512 × 512 observed HR reference.
Image arrays may be grayscale or RGB on the 0–255 scale. The estimated
`action_xy_hr` is an image displacement in HR-pixel units. In RGB mode,
encoder quality selects the matching luminance quantization table for the
frozen encoder. In bitstream mode, the JPEG's own table and signed luminance
indices are read directly. Specifying `--quality` in that mode checks that the
table matches the frozen encoder at that quality.

The three JSON outputs use the frozen arm names `jpeg_perimeter` (interval),
`dct_point_perimeter` (matched point), and `robust_rigid` (rigid).
The estimator is independent of SR predictions. Each output records a candidate
action, a gated action, and the decision reason.

## Additional experiments

The supplementary reproduction archive covers natural local motion with controlled
4x Q40 JPEG inputs and known injected shifts, two controlled DIV2K wide-band
deformation experiments, the CLIC rejection-rule diagnostic, and the
retrospective, prospective, and controlled crop-external tests.

1. [Download the complete reproduction archive](https://github.com/hoseamuyi-bit/jpeg-reference-alignment-sr/releases/download/natural-motion-reproduction-v1/JPEG_Reference_Alignment_TCSVT_natural_motion_reproduction.zip).
2. Extract it and run the commands in the included README. The [verification
   scripts and instructions](natural_motion/) are also available in this
   repository.

The CPU verification uses the archived scores, actions, and geometry records.
It recomputes the experiment outcomes and regenerates Tables S10-S16.
Pixel-level replay requires the original media and upstream model and metric
weights.

## Frozen records and audit scope

- `design/` gives the locked trial settings, endpoints and acceptance rules.
- `data/` gives the ordered source roster and the retained geometry decisions,
  score keys and values, and comparison orders. The recount computes executed
  geometry outcomes and reconstructs orders from scores.
- `audit/` gives original audit receipts, the original input-file digests and
  the checksums of the frozen files shipped here. The recount verifies these
  release checksums before processing the records.
- `estimator/` contains the projection, JPEG loss, rigid baseline, gate and
  controlled rendering functions. The example exercises those functions on
  generated data.

Raw media, model checkpoints, and metric weights are external inputs. Full
pixel-level repetition also requires regenerating the frozen predictions and
scores in the original numerical environment. The CPU recount starts from
the exported records. The included audit receipts document the independent
pixel replays on the designated source subsets.

Public source collections are [YouTube UGC](https://media.withyoutube.com/)
and [CLIC 2020](https://www.compression.cc/2020/). The frozen roster identifies
the source, split or category, and per-item hashes where carried by the
original manifest. SR outputs were produced by VOSR, Real-ESRGAN, SwinIR-S,
and bicubic interpolation. Pair orders use SHAFE, with PSNR, SSIM, and ST-LPIPS
as secondary metrics. The [companion protocol repository](https://github.com/hoseamuyi-bit/shafe-reproducibility/tree/4ac5177b3144c7418b7abb5e699914d978a0812b)
documents the earlier shared evaluation setup.
