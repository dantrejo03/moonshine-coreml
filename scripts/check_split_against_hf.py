"""Checks that the split model (src/moonshine_coreml/split_model.py) computes the same numbers as HF's model.generate().

  Encoder: EncoderWrapper's frames vs HF's encoder frames, on the real (non-padding) frames.
           HF gets each clip at its own length; the wrapper gets it padded to the fixed 35 s, so this also
           checks that the padding changes nothing.
  Decoder: DecoderWrapper's logits vs the logits generate() produced at each step (with its cache), when both
           are given the same tokens. Also checks that both pick the same next token at every step.

Run from the top of the repo: .venv/bin/python scripts/check_split_against_hf.py
Uses 20 clips spread across test-clean, including the shortest and longest. Takes about a minute.
"""

import argparse

import soundfile
import torch

from moonshine_coreml.hugging_face_model import (
    SAMPLE_RATE,
    load_model_and_tokenizer,
    max_token_count_for_audio,
    prepare_hugging_face_inputs,
)
from moonshine_coreml.librispeech import load_audio_samples, load_librispeech_test_clean_utterances
from moonshine_coreml.split_model import DecoderWrapper, EncoderWrapper, pad_to_fixed_length

# float32 values that differ only by rounding are well below these. A real mismatch (wrong window, mask or
# position embedding) gives differences of 0.1 or more.
MAX_ALLOWED_ENCODER_FRAME_DIFFERENCE = 1e-3
MAX_ALLOWED_LOGIT_DIFFERENCE = 1e-3


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--clip-count", type=int, default=20)
    arguments = argument_parser.parse_args()

    model, _ = load_model_and_tokenizer()
    # EncoderWrapper sets window B on the shared model, so the generate() calls below use window B too.
    encoder_wrapper = EncoderWrapper(model).eval()
    decoder_wrapper = DecoderWrapper(model).eval()

    utterances = load_librispeech_test_clean_utterances()
    utterances_by_length = sorted(utterances, key=lambda utterance: soundfile.info(utterance.audio_path).frames)
    spacing = (len(utterances_by_length) - 1) / (arguments.clip_count - 1)
    clips = [utterances_by_length[round(clip_number * spacing)] for clip_number in range(arguments.clip_count)]

    print(f"{'clip':18} {'seconds':>7} {'frames':>6} {'encoder diff':>12} {'tokens':>6} {'logit diff':>10} {'same pick':>9}")
    largest_encoder_difference = 0.0
    largest_logit_difference = 0.0
    mismatched_pick_count = 0
    total_step_count = 0
    for utterance in clips:
        audio_samples = load_audio_samples(utterance.audio_path)
        hugging_face_input_values, hugging_face_attention_mask = prepare_hugging_face_inputs(audio_samples)
        with torch.no_grad():
            # Encoder: compare only real frames. Padding frames differ by design, and the decoder masks them out.
            encoder_frames, encoder_frame_mask = encoder_wrapper(*pad_to_fixed_length(audio_samples))
            hugging_face_encoder_output = model.model.encoder(
                hugging_face_input_values, attention_mask=hugging_face_attention_mask
            )
            real_frame_count = int(encoder_frame_mask.sum())
            if real_frame_count != int(hugging_face_encoder_output.attention_mask.sum()):
                raise AssertionError(f"{utterance.utterance_id}: real frame counts differ")
            if encoder_frames.isnan().any():
                raise AssertionError(f"{utterance.utterance_id}: encoder frames contain NaN")
            encoder_difference = float(
                (encoder_frames[:, :real_frame_count]
                 - hugging_face_encoder_output.last_hidden_state[:, :real_frame_count]).abs().max()
            )

            # Decoder: replay generate()'s tokens through the wrapper one prefix at a time.
            generation = model.generate(
                hugging_face_input_values,
                attention_mask=hugging_face_attention_mask,
                max_length=max_token_count_for_audio(len(audio_samples)),
                output_logits=True,
                return_dict_in_generate=True,
            )
            generated_token_ids = generation.sequences
            clip_logit_difference = 0.0
            clip_mismatched_picks = 0
            for step_index, hugging_face_logits in enumerate(generation.logits):
                wrapper_logits = decoder_wrapper(
                    generated_token_ids[:, : step_index + 1], encoder_frames, encoder_frame_mask
                )
                clip_logit_difference = max(clip_logit_difference, float((wrapper_logits - hugging_face_logits).abs().max()))
                clip_mismatched_picks += int(wrapper_logits.argmax(-1) != hugging_face_logits.argmax(-1))

        step_count = len(generation.logits)
        print(f"{utterance.utterance_id:18} {len(audio_samples) / SAMPLE_RATE:7.2f} {real_frame_count:6} "
              f"{encoder_difference:12.2e} {step_count:6} {clip_logit_difference:10.2e} "
              f"{step_count - clip_mismatched_picks:4}/{step_count}")
        largest_encoder_difference = max(largest_encoder_difference, encoder_difference)
        largest_logit_difference = max(largest_logit_difference, clip_logit_difference)
        mismatched_pick_count += clip_mismatched_picks
        total_step_count += step_count

    encoder_passed = largest_encoder_difference <= MAX_ALLOWED_ENCODER_FRAME_DIFFERENCE
    decoder_passed = largest_logit_difference <= MAX_ALLOWED_LOGIT_DIFFERENCE and mismatched_pick_count == 0
    print(f"\nEncoder: largest difference {largest_encoder_difference:.2e} "
          f"(allowed {MAX_ALLOWED_ENCODER_FRAME_DIFFERENCE:.0e}) -> {'PASS' if encoder_passed else 'FAIL'}")
    print(f"Decoder: largest logit difference {largest_logit_difference:.2e} "
          f"(allowed {MAX_ALLOWED_LOGIT_DIFFERENCE:.0e}), same next token on "
          f"{total_step_count - mismatched_pick_count}/{total_step_count} steps -> {'PASS' if decoder_passed else 'FAIL'}")
    if not (encoder_passed and decoder_passed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
