"""Which neighbouring frames each encoder frame may attend to, and how to set that on the HF model.

An encoder window says which neighbouring 20 ms steps each step may attend to: frames_before steps of the
past and frames_after steps of the future. frames_after only applies to the layers that were trained with
lookahead (0, 1, 4 and 5); the other layers stay past-only, keeping the model's pattern. None means unlimited.
"""

from dataclasses import dataclass

from transformers import MoonshineStreamingForConditionalGeneration

# Stands in for "unlimited" in HF's window format; far longer than any LibriSpeech clip (about 4000 steps max).
UNLIMITED_FRAMES = 100_000


@dataclass(frozen=True)
class EncoderWindow:
    frames_before: int | None
    frames_after: int | None

    @property
    def label(self) -> str:
        before = "all" if self.frames_before is None else self.frames_before
        after = "all" if self.frames_after is None else self.frames_after
        return f"before={before}_after={after}"


# Window B, our reference: the paper's window, 4.34% WER on test-clean (results/window_comparison.log).
REFERENCE_ENCODER_WINDOW = EncoderWindow(frames_before=16, frames_after=4)


def lookahead_layer_indices(model: MoonshineStreamingForConditionalGeneration) -> set[int]:
    """The layers that shipped with any future context; read once from the untouched model config."""
    shipped_windows = model.config.encoder_config.sliding_windows
    return {layer_index for layer_index, (_, right) in enumerate(shipped_windows) if right > 0}


def set_encoder_window(
    model: MoonshineStreamingForConditionalGeneration, window: EncoderWindow, lookahead_layers: set[int]
) -> None:
    """Writes the window into the encoder config, which the encoder reads on every forward pass.

    HF's format is (left, right) with step t seeing t-(left-1) .. t+(right-1), so each count is stored plus one.
    """
    frames_before = UNLIMITED_FRAMES if window.frames_before is None else window.frames_before
    frames_after = UNLIMITED_FRAMES if window.frames_after is None else window.frames_after
    model.model.encoder.config.sliding_windows = [
        [frames_before + 1, frames_after + 1 if layer_index in lookahead_layers else 0]
        for layer_index in range(model.config.encoder_config.num_hidden_layers)
    ]
