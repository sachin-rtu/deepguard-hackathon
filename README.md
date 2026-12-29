# DeepGuard

DeepGuard began as a video deepfake detector for the Shankara Global Hackathon 2026. The project now also studies how video compression changes the way detectors rank genuine and manipulated clips.

[Compression study](research/README.md) · [Methods](research/METHODS.md) · [Hackathon results](RESULTS.md) · [Run the demo](#run-the-demo)

## What changes when compression changes?

On the same 518 Celeb-DF v2 videos, Xception's ROC AUC fell from **0.7972 to 0.5948** when we moved stronger H.264 compression from genuine clips to manipulated clips. GenD's AUC fell from **0.8859 to 0.8143**. The videos, sampled frames, crop coordinates and model weights stayed fixed.

<p align="center">
  <img src="research/figs/paired.png" width="620" alt="AUC gaps for Xception and GenD on Celeb-DF and FaceForensics++ under full and fixed-total compression assignments">
</p>

The plot also shows an exploratory comparison that keeps the number of strongly compressed videos fixed. The [study guide](research/README.md) explains the sample sizes, uncertainty ranges and limits of the comparison.

## Check the results

Run these commands from the repository root with Python 3.12. They use only the standard library. You can check the published numbers without downloading videos or model weights.

```bash
python3 research/check_tables.py
python3 -m unittest discover -s research -v
python3 test_models.py --summary model_comparison.csv
```

The last command summarizes a **separate 50-video hackathon run**. The [archived results](RESULTS.md) explain why that run cannot establish the models' general accuracy.

## Run the demo

The [Gradio app](Gradio.py) scores a single video with ResNet18. It averages eight frame scores and plots them at their original frame indices. A mean above 0.50 selects the fake label. The score alone cannot establish authenticity.

You need a trained two-class ResNet18 checkpoint to make predictions. Weights and videos are excluded from this repository. With no compatible checkpoint, the app opens with analysis disabled.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python Gradio.py --weights /path/to/deepfake_resnet18_t4.pth
```

Open the local URL printed by Gradio. The app uses CUDA when available and otherwise runs on CPU. If the checkpoint is named `deepfake_resnet18_t4.pth` beside the script, you can omit `--weights`.

## Work with the code

| Goal | Start here |
| --- | --- |
| Run the demo tests after installing its dependencies | `python -m unittest discover -s tests -v` |
| Compare ResNet18 with the temporal model | [Comparison instructions](RESULTS.md#run-a-new-comparison) |
| Inspect model definitions and frame sampling | [detectors.py](detectors.py) |
| Recreate the research figures | [Plot instructions](research/README.md#regenerate-the-plots) and [research dependencies](research/requirements.txt) |
| Find a follow-up task | [Project backlog](Tasks.md) |
