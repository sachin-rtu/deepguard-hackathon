# DeepGuard · How video compression changes deepfake detection

What happens to a detector's ranking when the **same videos** are recompressed, but the stronger H.264 setting moves from genuine clips to fakes?

On the Celeb-DF v2 test list, Xception's video ROC AUC went from **0.7972 to 0.5948** when we reversed the settings. The videos, detector weights, sampled frames and crop coordinates stayed fixed.

This repository contains the score analysis for an ongoing study of two frozen detectors, Xception and GenD CLIP-L/14. It includes eight aggregate tables, code for both plots and an independent check of the arithmetic. The study covers **802 videos** and **4,812 scores** across two detectors and three versions per video.

## Results

CRF 32 applies stronger compression than CRF 23. The **full gap** compares genuine 32 / fake 23 against genuine 23 / fake 32. One AUC point is 0.01. The **fixed total** is an exploratory comparison in which exactly half the videos receive each setting under both assignments.

| Dataset | Detector | Genuine 32 / fake 23 | Genuine 23 / fake 32 | Full gap (points) | Fixed total (points) |
| --- | --- | ---: | ---: | ---: | ---: |
| Celeb-DF v2 | Xception | 0.7972 | 0.5948 | +20.25 | +11.96 |
| Celeb-DF v2 | GenD | 0.8859 | 0.8143 | +7.16 | +2.97 |
| FF++ subset | Xception | 0.9649 | 0.8850 | +7.99 | +1.31 |
| FF++ subset | GenD | 0.9583 | 0.9412 | +1.72 | −1.42 |

Differences use unrounded scores. A positive gap means more fake–genuine comparisons ranked correctly when genuine clips received stronger compression.

<p align="center">
  <img src="figs/paired.png" width="610" alt="Swap gaps with resampling ranges. Both fixed-total ranges on the FF++ subset span zero.">
</p>

The lines span the central 95% of 10,000 resampling draws. The labeled FF++ sample includes only 18 source pairs. Both of its fixed-total ranges include zero. These results describe the evaluated pipelines and samples.

At a separate cutoff of 0.50, Xception detected 206 of 340 Celeb-DF fakes at CRF 23 and 103 at CRF 32. It lost 117 detections and gained 14. The [decision table](tables/operating_points.csv) gives both directions of change.

## Check the numbers

Run these commands from the folder containing this README. Both checks use only the Python standard library. No video files, model download or GPU are required.

```bash
python3 check_tables.py
python3 -m unittest -v
```

The first command checks the summary calculations across all eight CSVs. The tests also verify the fixed-total formula by enumerating all assignments for a small synthetic example with ties.

### Use the calculation on your own AUCs

```python
from metrics import CompressionGrid

grid = CompressionGrid(
    g23_f23=0.778205551884, g32_f23=0.797240581626,
    g23_f32=0.594762062128, g32_f32=0.632716457369,
)
print(f"Full gap {100 * grid.full_gap:+.2f} points")
print(f"Fixed total {100 * grid.fixed_total_gap(178/340):+.2f} points")
```

For the assignment rule, grouping assumptions and dataset split, see [Methods and data](METHODS.md).

### Regenerate the plots

Tested on Python 3.12. The following commands use the supplied aggregate tables.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python figures.py
```

The script writes PNG previews and PDF figures in `figs/`. The [class-ratio plot](figs/ratios.png) explores how the allocation changes with the ratio of genuine to fake clips.

## What can be reproduced

| Task | Inputs |
| --- | --- |
| Check arithmetic and run unit tests | Included CSVs and standard Python |
| Redraw figures | Included CSVs and packages in [requirements.txt](requirements.txt) |
| Recompute resampling and allocation estimates | Private V11 score archive and [analysis.py](analysis.py) |
| Repeat neural inference | Authorized video files, trained checkpoints and the original Kaggle pipelines |

Videos, per-clip records, weights and notebooks containing identifiers are excluded. The manuscript is under revision. This repository reports a study of existing models and makes no claim of peer review.

## Credits

The study uses [DeepfakeBench Xception](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1), [GenD CLIP-L/14](https://huggingface.co/yermandy/GenD_CLIP_L_14), [Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics) and [FaceForensics++](https://github.com/ondyari/FaceForensics). See [Methods and data](METHODS.md#references) for the research sources.

OpenAI ChatGPT (Codex) assisted with experiment design, analysis code, plotting, tests and documentation. Figures and tables use measured scores from the Kaggle runs.
