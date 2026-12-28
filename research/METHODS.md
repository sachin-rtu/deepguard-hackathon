# Methods and data

[Return to the results](README.md)

## Evaluation sets

The numbers in the first column identify the original runs. Each file enters one cohort.

| Cohort | Dataset | Genuine | Fake | Purpose |
| --- | --- | ---: | ---: | --- |
| 8 | Celeb-DF v2 test list | 178 | 340 | Primary Xception comparison |
| 9 | FF++ c23, 18 complete test pairs | 36 | 144 | Secondary ranking comparison |
| 10 | FF++ c23, 52 other test pairs | 104 | 0 | False alarms only |

The 178 genuine Celeb-DF videos include 108 celebrity clips and 70 YouTube clips. Each complete FF++ pair contributes two originals and eight edits across Deepfakes, Face2Face, FaceSwap and NeuralTextures. Availability in the input determined which pairs entered the labeled FF++ sample. The follow-up contains no fakes, so recall and ROC AUC are undefined there.

The primary Xception comparison was specified before its inference. Earlier experiments with GenD and ResNet18 informed the choice of videos and hypothesis. The fixed-total control, common-ratio calculations, allocation simulations and subset exclusions were added after inspecting results.

## Scoring protocol

- Start both additional H.264 encodes from the supplied video. Use FFmpeg 6.1.1, libx264, CRF 23 or 32, veryfast, two encoder threads and yuv420p. FF++ c23 describes the supplied files.
- Sample frames 16, 51, 86, 121, 156, 191, 226 and 261, counting from zero. For shorter clips, round eight equally spaced indices over the available frames.
- Use the median center and side length from the largest detected frontal face in each sampled frame. Enlarge the square by 1.5. If every detection fails, center a square covering 65% of the shorter dimension. Retain those clips.
- Reuse the same crop coordinates and frame indices across encodes. Use 256-pixel RGB inputs normalized with mean and standard deviation 0.5 for Xception, and 224-pixel RGB inputs with CLIP normalization for GenD.
- Average the eight class-1 softmax scores to obtain one fake score. AUC uses the full ranking. For the decision analysis, a score of 0.50 or higher triggers a flag.

The detector pipelines differ in training, input size and normalization. A difference in the gaps cannot be attributed to architecture alone. Small differences in pixel-change summaries occurred between runs for 15 of 802 clips. See [sensitivity checks](tables/sensitivity.csv).

## Why hold the total fixed?

On Celeb-DF, assigning CRF 32 to every genuine clip puts 178 clips at that setting. Reversing the assignment puts 340 at CRF 32. To hold the count at 259, the first allocation uses all 178 genuine clips and 81 randomly selected fakes. The second uses 259 randomly selected fakes and no genuine clips. Each selection is uniform without replacement.

Let A and B denote the AUCs under the two full assignments in the README. L and H are the AUCs when both classes use 23 and 32 respectively. For R genuine and F fake videos with R ≤ F and even R + F, let q = (F − R) / (2F). A fake receives 32 with probability q in the first allocation and 1 − q in the second. In each allocation the genuine scores are fixed. Averaging each fake's contribution gives the exact expected AUCs.

```text
E1 = (1 − q) A + q H
E2 = q L + (1 − q) B
Expected gap = (1 − q)(A − B) + q(H − L)
```

Changing R/F in this expression changes the allocation probabilities. It leaves the four measured AUCs fixed. The control fixes counts at each nominal CRF and weakens the association between setting and label. It does not control actual bitrate or perceived quality.

![Expected fixed-total gaps at target class ratios from 1 to 4 through 1 to 1](figs/ratios.png)

## Two different sources of variation

1. **Which sources are in the evaluation?** Resample FF++ source pairs together. For Celeb-DF, resample 56 filename IDs and weight each fake by the product of its two ID counts. Separately resample YouTube originals. Share the same weights across both detectors and all conditions. Use 10,000 draws with seed 2026.
2. **Which fakes get stronger compression?** Hold the videos fixed. For each random ordering of the fakes, keep the first (F − R)/2 at 32, exchange the next R and keep the remainder at 23. Use 10,000 permutations with seed 417.

The middle 95% of the draws describes variation under each stated procedure. Filename identifiers may miss dependencies. Comparisons that share clips are dependent.

## Data dictionary

AUCs, scores and rates use the original scale. Multiply changes by 100 for AUC points or percentage points.

| CSV | Contents |
| --- | --- |
| [auc_grid](tables/auc_grid.csv) | Nine genuine and fake settings per labeled cohort and detector |
| [rankings](tables/rankings.csv) | AUCs, gains and losses in ordering, and FF++ manipulation methods |
| [fixed_count](tables/fixed_count.csv) | Expected values with half of the sample at each setting |
| [ratios](tables/ratios.csv) | Hypothetical target ratios and pointwise resampling ranges |
| [allocations](tables/allocations.csv) | Permutations conditional on the observed videos |
| [resampling](tables/resampling.csv) | Paired source resampling and between-detector contrasts |
| [operating_points](tables/operating_points.csv) | Flags and transitions at a cutoff of 0.50 |
| [sensitivity](tables/sensitivity.csv) | Exploratory exclusions and full-sample references |

## Recompute from a private archive

Only run this step with a compatible private V11 results archive. Keep that file outside the repository. After installing the requirements, run the following from this directory.

```bash
python analysis.py /path/to/private/dg_v11_results.zip
diff -ru tables build/tables
```

The archive must contain the V11 protocol, scores, AUC grid, rankings, operating points and resampling CSVs. The script checks them against direct rank calculations and writes new aggregates to `build/tables/`. This step reads existing scores. To access the benchmark videos, follow the dataset owners' procedures.

## References

- [Rössler et al., FaceForensics++, ICCV 2019](https://doi.org/10.1109/ICCV.2019.00009)
- [Li et al., Celeb-DF, CVPR 2020](https://doi.org/10.1109/CVPR42600.2020.00327)
- [Yan et al., DeepfakeBench, NeurIPS 2023](https://arxiv.org/abs/2307.01426)
- [Yermakov et al., Deepfake Detection that Generalizes Across Benchmarks, WACV 2026](https://doi.org/10.1109/WACV61042.2026.00082)
- [Cavia et al., Real-Time Deepfake Detection in the Real-World](https://arxiv.org/abs/2406.09398)
- [Perelli et al., Robust deepfake detection in compressed videos with scalable network strategies](https://doi.org/10.1016/j.eswa.2026.131761)
- [Hsu, What a Deepfake Score Does Not Tell You](https://arxiv.org/abs/2612.30036)
