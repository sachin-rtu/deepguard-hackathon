# Hackathon model comparison

[Project overview](README.md) · [Archived predictions](model_comparison.csv) · [Separate compression study](research/README.md)

The original hackathon run used 25 genuine and 25 manipulated FaceForensics++ videos at c23. These counts come directly from the saved labels and predictions.

| Model | Genuine classified correctly | Manipulated classified correctly | False positives | False negatives | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet18 baseline | 25/25 | 0/25 | 0 | 25 | 25/50 (50%) |
| ResNet18 + BiLSTM + Transformer | 16/25 | 25/25 | 9 | 0 | 41/50 (82%) |

The temporal model caught all 25 manipulated videos and flagged nine genuine videos. The baseline labeled every video as real. The observed difference was 16 correct predictions, or 32 percentage points.

## How to interpret the archive

- The original comparison script could continue after a checkpoint failed to load. The CSV contains no checkpoint identifiers or loading logs, so the state of the models in this run is uncertain.
- Every manipulated row lists `c23` in the `fake_type` column. This is a compression setting. The archive cannot support separate accuracy estimates for each manipulation method.
- The original script took the first files returned by the filesystem. The sample is small and the train/test separation cannot be verified from the CSV.
- The comparison baseline used the fifth of eight sampled frames. The [interactive demo](Gradio.py) averages all eight scores. The [compression study](research/README.md) uses different detectors and reports ROC AUC.

To recalculate the counts without loading any models, run the following from the repository root.

```bash
python3 test_models.py --summary model_comparison.csv
```

## Run a new comparison

Install the [demo dependencies](README.md#run-the-demo). Supply compatible trained state dictionaries for both [models](detectors.py) and an authorized FaceForensics++ subset with `original_sequences/` and `manipulated_sequences/` under the dataset directory. Point the script at a subset containing only the split and compression setting you want to evaluate.

```bash
python test_models.py \
  --dataset /path/to/ffpp-subset \
  --baseline /path/to/deepfake_resnet18_t4.pth \
  --temporal /path/to/temporal_deepfake_detector_best.pth \
  --per-class 25 --seed 0 \
  --output runs/comparison.csv
```

The script samples from sorted MP4 paths using the supplied seed. This creates a fresh comparison and may select different clips from the archived run. It stops if weights are missing or incompatible, a sample cannot be decoded, or the output already exists. Keep generated per-video files in the ignored `runs/` directory.
