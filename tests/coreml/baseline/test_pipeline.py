"""The baseline's Core ML packages joined, against HF's full model: the same token ids as generate(), on every test
signal.

The reference is generate() itself, never other code we wrote. Identical token ids is stricter than word error rate:
two transcripts can have the same number of word errors and still differ, and a mismatch points to the exact step.
  float32 checks the join and the stopping rule with precision out of the way.
  float16 is what ships, held to identical too; a mismatch reports how close HF's own scores were at that step.

    .venv/bin/python -m pytest tests/coreml/baseline/test_pipeline.py -s   # -s prints each signal's result
"""

import pytest

from moonshine_coreml.coreml_tools.prediction import COMPUTE_UNITS_BY_PRECISION
from moonshine_coreml.versions.baseline.coreml import BaselineTranscriber

PRECISION_NAMES = list(COMPUTE_UNITS_BY_PRECISION)


@pytest.fixture(scope="session")
def transcribers_by_precision(
    coreml_encoders_by_precision, coreml_decoders_by_precision, reference_model_and_tokenizer
) -> dict[str, BaselineTranscriber]:
    _, tokenizer = reference_model_and_tokenizer
    return {
        precision_name: BaselineTranscriber(
            coreml_encoders_by_precision[precision_name], coreml_decoders_by_precision[precision_name], tokenizer
        )
        for precision_name in PRECISION_NAMES
    }


@pytest.mark.parametrize("precision_name", PRECISION_NAMES)
def test_token_ids_match_generate(
    transcribers_by_precision,
    reference_model_and_tokenizer,
    generate_reference,
    test_audio_samples,
    precision_name,
    request,
):
    _, tokenizer = reference_model_and_tokenizer
    transcriber = transcribers_by_precision[precision_name]
    coreml_token_ids = transcriber.transcribe_token_ids(test_audio_samples)
    hugging_face_token_ids = generate_reference.token_ids[0].tolist()

    if coreml_token_ids == hugging_face_token_ids:
        print(f"\n  {request.node.callspec.id}: {len(coreml_token_ids)} tokens, identical")
        return
    first_difference = next(
        (position for position, (coreml_token_id, hugging_face_token_id)
         in enumerate(zip(coreml_token_ids, hugging_face_token_ids)) if coreml_token_id != hugging_face_token_id),
        None,
    )
    if first_difference is None:
        pytest.fail(f"one is a prefix of the other: Core ML {len(coreml_token_ids)} tokens, HF {len(hugging_face_token_ids)}")
    # The token at position p was picked at step p - 1, from the scores after the first p tokens.
    hugging_face_logits = generate_reference.logits_per_step[first_difference - 1][0]
    coreml_pick, hugging_face_pick = coreml_token_ids[first_difference], hugging_face_token_ids[first_difference]
    hugging_face_gap = float(hugging_face_logits[hugging_face_pick] - hugging_face_logits[coreml_pick])
    pytest.fail(
        f"tokens part at position {first_difference} of {len(hugging_face_token_ids)}: Core ML {coreml_pick}, "
        f"HF {hugging_face_pick}, which HF scored {hugging_face_gap:.3f} higher.\n"
        f"  Core ML: {tokenizer.decode(coreml_token_ids, skip_special_tokens=True)}\n"
        f"  HF:      {tokenizer.decode(hugging_face_token_ids, skip_special_tokens=True)}"
    )
