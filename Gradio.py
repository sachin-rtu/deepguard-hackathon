"""Local single-video demo for the DeepGuard baseline."""

import argparse
from pathlib import Path
from statistics import mean

import gradio as gr
import plotly.graph_objects as go

from detectors import BASELINE_WEIGHTS, DEVICE, extract_frames, fake_scores, load_detector


def timeline(indices, scores):
    chart = go.Figure(
        go.Scatter(
            x=indices,
            y=scores,
            mode="lines+markers",
            name="Fake score",
            line={"color": "#0f766e", "width": 3},
            hovertemplate="Frame %{x}<br>Score %{y:.3f}<extra></extra>",
        )
    )
    chart.add_hline(y=0.5, line_dash="dot", line_color="#64748b")
    chart.update_layout(
        template="plotly_white",
        xaxis_title="Video frame",
        yaxis_title="Fake score",
        yaxis_range=[0, 1],
        height=310,
        margin={"l": 50, "r": 20, "t": 20, "b": 50},
    )
    return chart


def analyze_video(video_path, model):
    if not video_path:
        return "Choose a video to analyze.", None
    if model is None:
        return "Model unavailable. Load trained weights before analyzing a video.", None
    try:
        indices, frames = extract_frames(video_path)
        scores = fake_scores(model, frames)
    except (ValueError, RuntimeError) as error:
        return f"Analysis stopped. {error}", None

    average = mean(scores)
    label = "Fake" if average > 0.5 else "Real"
    summary = (
        f"### {label} · model prediction\n\n"
        f"Mean fake score **{average:.3f}** across {len(scores)} samples "
        f"from {len(set(indices))} distinct frames."
    )
    return summary, timeline(indices, scores)


def build_demo(weights=BASELINE_WEIGHTS):
    try:
        model = load_detector(weights)
        status = f"ResNet18 loaded on {DEVICE}."
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        # Leave the instructions visible, but never score with untrained weights.
        print(f"Could not load checkpoint: {error}")
        model = None
        status = (
            "**Model unavailable.** Supply a trained two-class ResNet18 checkpoint "
            "with `python Gradio.py --weights PATH` and restart the app."
        )

    with gr.Blocks(title="DeepGuard", analytics_enabled=False) as demo:
        gr.Markdown(
            "# DeepGuard\n"
            "The baseline averages the fake scores of eight evenly spaced frames. "
            "A mean above 0.50 selects the fake label. Compression can affect the score, "
            "so a prediction alone cannot establish authenticity."
        )
        gr.Markdown(status)
        with gr.Row():
            with gr.Column():
                video = gr.Video(
                    label="Video", sources=["upload"], interactive=model is not None
                )
                run = gr.Button(
                    "Analyze video", variant="primary", interactive=model is not None
                )
            with gr.Column():
                result = gr.Markdown()
                plot = gr.Plot(label="Frame scores")
        video.change(lambda: ("", None), inputs=[], outputs=[result, plot], queue=False)
        run.click(
            lambda path: analyze_video(path, model), inputs=video, outputs=[result, plot]
        )
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=BASELINE_WEIGHTS)
    args = parser.parse_args()
    build_demo(args.weights).launch(share=False)
