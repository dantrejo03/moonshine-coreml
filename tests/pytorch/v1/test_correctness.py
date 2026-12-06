"""versions/v1/pytorch.py against HF: each module on its own, then Embedder and Encoder joined.

HF gets each clip at its own length. Its frames where Embedder ends and Encoder begins (the input of its linear
layer) are captured as it runs, so each module has HF's own input or output to be compared with. V1's inputs are
zero-padded to 35 s, as the baseline's are.

The masks, frame count formula and token ids are pytorch_support.py's copies of the baseline's;
tests/pytorch/baseline/test_correctness.py tests them.
"""

from dataclasses import dataclass

import pytest
import torch

from moonshine_coreml.reference.hugging_face_model import (
    SAMPLES_PER_FRAME,
    START_OF_TRANSCRIPT_TOKEN_ID,
    prepare_hugging_face_inputs,
)
from moonshine_coreml.versions.v1.pytorch_support import (
    AUDIO_FRAME_COUNT,
    ENCODER_FRAME_COUNT,
    MAX_DECODER_TOKEN_COUNT,
    prepare_encoder_inputs,
)
from moonshine_coreml.versions.v1.pytorch import Decoder, Embedder, Encoder

# The same bars as the baseline's: float32 rounding gives encoder frame differences around 1e-5, logits around 5e-5.
MAX_ALLOWED_ENCODER_FRAME_DIFFERENCE = 1e-3
MAX_ALLOWED_LOGIT_DIFFERENCE = 1e-3


@pytest.fixture(scope="module")
def embedder_v1(reference_model_and_tokenizer) -> Embedder:
    model, _ = reference_model_and_tokenizer
    return Embedder(model).eval()


@pytest.fixture(scope="module")
def whole_recording_encoder(reference_model_and_tokenizer) -> Encoder:
    model, _ = reference_model_and_tokenizer
    return Encoder(model).eval()


@pytest.fixture(scope="module")
def decoder_v1(reference_model_and_tokenizer) -> Decoder:
    model, _ = reference_model_and_tokenizer
    return Decoder(model).eval()


@dataclass(frozen=True)
class HuggingFaceEncoderReference:
    normalized_audio_frames: torch.Tensor  # [1, the clip's 5 ms frame count, 80], what HF's linear layer gets
    encoder_frames: torch.Tensor  # [1, real encoder frame count, 320]


@pytest.fixture(scope="module")
def hugging_face_encoder_reference(reference_model_and_tokenizer, test_audio_samples) -> HuggingFaceEncoderReference:
    model, _ = reference_model_and_tokenizer
    captured_linear_inputs = []
    hook = model.model.encoder.embedder.linear.register_forward_pre_hook(
        lambda module, inputs: captured_linear_inputs.append(inputs[0].clone())
    )
    try:
        with torch.no_grad():
            encoder_output = model.model.encoder(*prepare_hugging_face_inputs(test_audio_samples))
    finally:
        hook.remove()
    (normalized_audio_frames,) = captured_linear_inputs
    return HuggingFaceEncoderReference(normalized_audio_frames, encoder_output.last_hidden_state)


def test_embedder_frames_match_hugging_face(embedder_v1, hugging_face_encoder_reference, test_audio_samples):
    audio_input, _ = prepare_encoder_inputs(test_audio_samples)
    with torch.no_grad():
        normalized_audio_frames = embedder_v1(audio_input)
    assert normalized_audio_frames.shape == (1, AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME) == (1, 7000, 80)
    hugging_face_frames = hugging_face_encoder_reference.normalized_audio_frames
    clip_frame_count = hugging_face_frames.shape[1]
    largest_difference = float((normalized_audio_frames[:, :clip_frame_count] - hugging_face_frames).abs().max())
    assert largest_difference <= MAX_ALLOWED_ENCODER_FRAME_DIFFERENCE
    # The encoder's test pads HF's frames with zeros, as the embedder does here.
    assert torch.all(normalized_audio_frames[:, clip_frame_count:] == 0)


def test_encoder_frames_match_hugging_face(whole_recording_encoder, hugging_face_encoder_reference, test_audio_samples):
    _, encoder_frame_mask = prepare_encoder_inputs(test_audio_samples)
    hugging_face_audio_frames = hugging_face_encoder_reference.normalized_audio_frames
    normalized_audio_frames = torch.zeros(1, AUDIO_FRAME_COUNT, SAMPLES_PER_FRAME)
    normalized_audio_frames[:, : hugging_face_audio_frames.shape[1]] = hugging_face_audio_frames
    with torch.no_grad():
        encoder_frames = whole_recording_encoder(normalized_audio_frames, encoder_frame_mask)
    assert_encoder_frames_match(encoder_frames, hugging_face_encoder_reference.encoder_frames)


def test_embedder_and_encoder_joined_match_hugging_face(
    embedder_v1, whole_recording_encoder, hugging_face_encoder_reference, test_audio_samples
):
    audio_input, encoder_frame_mask = prepare_encoder_inputs(test_audio_samples)
    with torch.no_grad():
        encoder_frames = whole_recording_encoder(embedder_v1(audio_input), encoder_frame_mask)
    assert_encoder_frames_match(encoder_frames, hugging_face_encoder_reference.encoder_frames)


def assert_encoder_frames_match(encoder_frames: torch.Tensor, hugging_face_frames: torch.Tensor) -> None:
    assert encoder_frames.shape[1] == ENCODER_FRAME_COUNT
    real_frame_count = hugging_face_frames.shape[1]
    largest_difference = float((encoder_frames[:, :real_frame_count] - hugging_face_frames).abs().max())
    assert largest_difference <= MAX_ALLOWED_ENCODER_FRAME_DIFFERENCE
    # The decoder masks padding frames out, but a NaN there would still leak through as NaN x 0 = NaN.
    assert torch.isfinite(encoder_frames).all()


def test_logits_match_generate_at_every_step(decoder_v1, generate_reference):
    with torch.no_grad():
        for step_index, hugging_face_logits in enumerate(generate_reference.logits_per_step):
            decoder_logits = decoder_v1(
                generate_reference.token_ids[:, : step_index + 1],
                generate_reference.encoder_frames,
                generate_reference.encoder_frame_mask,
            )
            assert float((decoder_logits - hugging_face_logits).abs().max()) <= MAX_ALLOWED_LOGIT_DIFFERENCE, step_index
            assert int(decoder_logits.argmax()) == int(hugging_face_logits.argmax()), step_index


def test_matches_hugging_face_at_the_longest_token_input(reference_model_and_tokenizer, decoder_v1):
    # The token count is the one input that varies. Real clips stop well short of the cap, so this checks the
    # cap against HF's own decoder forward, which builds its own masks.
    model, _ = reference_model_and_tokenizer
    generator = torch.Generator().manual_seed(0)
    hidden_size = model.model.decoder.config.hidden_size
    token_ids = torch.randint(3, model.config.vocab_size, (1, MAX_DECODER_TOKEN_COUNT), generator=generator)
    encoder_frames = torch.randn(1, ENCODER_FRAME_COUNT, hidden_size, generator=generator)
    encoder_frame_mask = (torch.arange(ENCODER_FRAME_COUNT)[None, :] < ENCODER_FRAME_COUNT // 3).to(torch.int32)
    with torch.no_grad():
        decoder_logits = decoder_v1(token_ids.to(torch.int32), encoder_frames, encoder_frame_mask)
        hugging_face_output = model.model.decoder(
            input_ids=token_ids,
            encoder_hidden_states=encoder_frames.clone(),
            encoder_attention_mask=encoder_frame_mask.bool(),
            use_cache=False,
        )
        hugging_face_logits = model.proj_out(hugging_face_output.last_hidden_state[:, -1])
    assert float((decoder_logits - hugging_face_logits).abs().max()) <= MAX_ALLOWED_LOGIT_DIFFERENCE


def test_does_not_modify_the_encoder_frames_it_is_given(decoder_v1, generate_reference):
    # HF's decoder adds its position embedding to the encoder frames in place. Decoder is called
    # with the same frames on every step, so it must leave them untouched or the embedding piles up.
    encoder_frames = generate_reference.encoder_frames.clone()
    token_ids = torch.tensor([[START_OF_TRANSCRIPT_TOKEN_ID]], dtype=torch.int32)
    with torch.no_grad():
        first_logits = decoder_v1(token_ids, encoder_frames, generate_reference.encoder_frame_mask)
        second_logits = decoder_v1(token_ids, encoder_frames, generate_reference.encoder_frame_mask)
    assert torch.equal(encoder_frames, generate_reference.encoder_frames)
    assert torch.equal(first_logits, second_logits)
