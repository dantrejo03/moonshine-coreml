"""versions/baseline/pytorch.py against HF: tests/pytorch/test_encoder.py and test_decoder.py, carried over.

HF gets each clip at its own length, with the sample mask that makes it apply window B. BaselineEncoder gets the
clip zero-padded to 35 s with the frame mask from prepare_encoder_inputs. So these tests also show that the fixed
length, the caller-made mask and the maskless embedder change no real frame.

BaselineDecoder gets HF's encoder output (padded to the fixed frame count, with its mask), not BaselineEncoder's,
so a failure there can only be the decoder's. Each step it gets the tokens HF's generate() chose so far, and its
scores are compared with the scores generate() produced at that step using its cache.
"""

from dataclasses import dataclass

import pytest
import torch
from transformers.masking_utils import create_bidirectional_mask, create_causal_mask
from transformers.models.moonshine_streaming.modeling_moonshine_streaming import sliding_window_mask_function

from moonshine_coreml.reference.hugging_face_model import (
    END_OF_TRANSCRIPT_TOKEN_ID,
    SAMPLES_PER_FRAME,
    START_OF_TRANSCRIPT_TOKEN_ID,
    prepare_hugging_face_inputs,
)
from moonshine_coreml.versions.baseline.pytorch import (
    ENCODER_FRAME_COUNT,
    MAX_DECODER_TOKEN_COUNT,
    BaselineDecoder,
    BaselineEncoder,
    build_causal_attention_mask,
    build_cross_attention_mask,
    build_window_attention_mask,
    count_real_encoder_frames,
    prepare_encoder_inputs,
)

# float32 rounding gives differences around 1e-5. Counting the padded clip's frames as real gave 2.5.
MAX_ALLOWED_ENCODER_FRAME_DIFFERENCE = 1e-3
# float32 rounding gives differences around 5e-5. Logits themselves range over tens.
MAX_ALLOWED_LOGIT_DIFFERENCE = 1e-3


# These replace tests/conftest.py's fixtures of the same names, which build the classes in pytorch/encoder.py and
# pytorch/decoder.py.
@pytest.fixture(scope="module")
def baseline_encoder(reference_model_and_tokenizer) -> BaselineEncoder:
    model, _ = reference_model_and_tokenizer
    return BaselineEncoder(model).eval()


@pytest.fixture(scope="module")
def baseline_decoder(reference_model_and_tokenizer) -> BaselineDecoder:
    model, _ = reference_model_and_tokenizer
    return BaselineDecoder(model).eval()


@dataclass(frozen=True)
class EncoderOutputs:
    baseline_frames: torch.Tensor  # [1, 1750, 320]
    baseline_frame_mask: torch.Tensor  # int32 [1, 1750]
    hugging_face_frames: torch.Tensor  # [1, real frame count, 320]


@pytest.fixture(scope="module")
def encoder_outputs(reference_model_and_tokenizer, baseline_encoder, test_audio_samples) -> EncoderOutputs:
    model, _ = reference_model_and_tokenizer
    audio_input, encoder_frame_mask = prepare_encoder_inputs(test_audio_samples)
    with torch.no_grad():
        baseline_frames = baseline_encoder(audio_input, encoder_frame_mask)
        hugging_face_frames = model.model.encoder(*prepare_hugging_face_inputs(test_audio_samples)).last_hidden_state
    return EncoderOutputs(baseline_frames, encoder_frame_mask, hugging_face_frames)


def test_real_frame_count_formula_matches_hugging_face(reference_model_and_tokenizer):
    model, _ = reference_model_and_tokenizer
    sample_counts = torch.arange(1, 20 * SAMPLES_PER_FRAME)
    # HF's reference input is the clip rounded up to whole 5 ms frames, so that is what HF's formula gets.
    padded_sample_counts = -(-sample_counts // SAMPLES_PER_FRAME) * SAMPLES_PER_FRAME
    assert torch.equal(
        count_real_encoder_frames(sample_counts), model._get_feat_extract_output_lengths(padded_sample_counts)
    )


def test_window_attention_mask_matches_hugging_face(reference_model_and_tokenizer):
    model, _ = reference_model_and_tokenizer
    encoder_config = model.model.encoder.config
    frame_count, real_frame_count = 40, 27
    real_frame_mask = torch.arange(frame_count)[None, :] < real_frame_count
    for sliding_window in encoder_config.sliding_windows:
        hugging_face_mask = create_bidirectional_mask(
            config=encoder_config,
            inputs_embeds=torch.zeros(1, frame_count, encoder_config.hidden_size),
            attention_mask=real_frame_mask,
            and_mask_function=sliding_window_mask_function(sliding_window),
        )
        assert torch.equal(build_window_attention_mask(real_frame_mask, sliding_window), hugging_face_mask)


def test_marks_as_many_real_frames_as_hugging_face_makes(encoder_outputs):
    assert int(encoder_outputs.baseline_frame_mask.sum()) == encoder_outputs.hugging_face_frames.shape[1]


def test_real_frames_match_hugging_face(encoder_outputs):
    real_frame_count = encoder_outputs.hugging_face_frames.shape[1]
    largest_difference = float(
        (encoder_outputs.baseline_frames[:, :real_frame_count] - encoder_outputs.hugging_face_frames).abs().max()
    )
    assert largest_difference <= MAX_ALLOWED_ENCODER_FRAME_DIFFERENCE


def test_padding_frames_are_finite(encoder_outputs):
    # The decoder masks padding frames out, but a NaN there would still leak through as NaN x 0 = NaN.
    assert torch.isfinite(encoder_outputs.baseline_frames).all()


def test_token_ids_match_the_model_config(reference_model_and_tokenizer):
    model, _ = reference_model_and_tokenizer
    assert model.generation_config.decoder_start_token_id == START_OF_TRANSCRIPT_TOKEN_ID
    assert model.generation_config.eos_token_id == END_OF_TRANSCRIPT_TOKEN_ID


def test_causal_attention_mask_matches_hugging_face(reference_model_and_tokenizer):
    model, _ = reference_model_and_tokenizer
    decoder_config = model.model.decoder.config
    for token_count in [1, 2, 7]:
        hugging_face_mask = create_causal_mask(
            config=decoder_config,
            inputs_embeds=torch.zeros(1, token_count, decoder_config.hidden_size),
            attention_mask=None,
            past_key_values=None,
            # By default HF skips the mask and uses SDPA's is_causal flag instead; this asks for the mask.
            allow_is_causal_skip=False,
        )
        assert torch.equal(build_causal_attention_mask(token_count), hugging_face_mask)


def test_cross_attention_mask_matches_hugging_face(reference_model_and_tokenizer):
    model, _ = reference_model_and_tokenizer
    decoder_config = model.model.decoder.config
    token_count, frame_count, real_frame_count = 3, 40, 27
    real_frame_mask = torch.arange(frame_count)[None, :] < real_frame_count
    hugging_face_mask = create_bidirectional_mask(
        config=decoder_config,
        inputs_embeds=torch.zeros(1, token_count, decoder_config.hidden_size),
        attention_mask=real_frame_mask,
        encoder_hidden_states=torch.zeros(1, frame_count, decoder_config.hidden_size),
    )
    assert torch.equal(build_cross_attention_mask(real_frame_mask).expand_as(hugging_face_mask), hugging_face_mask)


def test_logits_match_generate_at_every_step(baseline_decoder, generate_reference):
    with torch.no_grad():
        for step_index, hugging_face_logits in enumerate(generate_reference.logits_per_step):
            baseline_logits = baseline_decoder(
                generate_reference.token_ids[:, : step_index + 1],
                generate_reference.encoder_frames,
                generate_reference.encoder_frame_mask,
            )
            assert float((baseline_logits - hugging_face_logits).abs().max()) <= MAX_ALLOWED_LOGIT_DIFFERENCE, step_index
            assert int(baseline_logits.argmax()) == int(hugging_face_logits.argmax()), step_index


def test_matches_hugging_face_at_the_longest_token_input(reference_model_and_tokenizer, baseline_decoder):
    # The token count is the one input that varies. Real clips stop well short of the cap, so this checks the
    # cap against HF's own decoder forward, which builds its own masks.
    model, _ = reference_model_and_tokenizer
    generator = torch.Generator().manual_seed(0)
    hidden_size = model.model.decoder.config.hidden_size
    token_ids = torch.randint(3, model.config.vocab_size, (1, MAX_DECODER_TOKEN_COUNT), generator=generator)
    encoder_frames = torch.randn(1, ENCODER_FRAME_COUNT, hidden_size, generator=generator)
    encoder_frame_mask = (torch.arange(ENCODER_FRAME_COUNT)[None, :] < ENCODER_FRAME_COUNT // 3).to(torch.int32)
    with torch.no_grad():
        baseline_logits = baseline_decoder(token_ids.to(torch.int32), encoder_frames, encoder_frame_mask)
        hugging_face_output = model.model.decoder(
            input_ids=token_ids,
            encoder_hidden_states=encoder_frames.clone(),
            encoder_attention_mask=encoder_frame_mask.bool(),
            use_cache=False,
        )
        hugging_face_logits = model.proj_out(hugging_face_output.last_hidden_state[:, -1])
    assert float((baseline_logits - hugging_face_logits).abs().max()) <= MAX_ALLOWED_LOGIT_DIFFERENCE


def test_does_not_modify_the_encoder_frames_it_is_given(baseline_decoder, generate_reference):
    # HF's decoder adds its position embedding to the encoder frames in place. The baseline decoder is called
    # with the same frames on every step, so it must leave them untouched or the embedding piles up.
    encoder_frames = generate_reference.encoder_frames.clone()
    token_ids = torch.tensor([[START_OF_TRANSCRIPT_TOKEN_ID]], dtype=torch.int32)
    with torch.no_grad():
        first_logits = baseline_decoder(token_ids, encoder_frames, generate_reference.encoder_frame_mask)
        second_logits = baseline_decoder(token_ids, encoder_frames, generate_reference.encoder_frame_mask)
    assert torch.equal(encoder_frames, generate_reference.encoder_frames)
    assert torch.equal(first_logits, second_logits)
