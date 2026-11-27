"""generate()'s greedy loop, for any decoder that scores the next token: PyTorch modules and Core ML packages alike."""

from collections.abc import Callable

import numpy

from moonshine_coreml.reference.hugging_face_model import END_OF_TRANSCRIPT_TOKEN_ID, START_OF_TRANSCRIPT_TOKEN_ID


def greedy_decode(score_next_token: Callable[[numpy.ndarray], numpy.ndarray], max_token_count: int) -> list[int]:
    """generate()'s greedy loop, counted the same way. Starting from the start token, score_next_token gets every token
    so far (int32 [1, token_count]) and returns the scores for the next one ([1, vocabulary_size]), and the highest
    score is appended. The loop stops after appending the end token, or when the transcript reaches max_token_count
    (start token included, as generate()'s max_length counts it). The model's generation config changes no scores, so
    the highest raw score is generate()'s pick."""
    token_ids = [START_OF_TRANSCRIPT_TOKEN_ID]
    while len(token_ids) < max_token_count:
        logits = score_next_token(numpy.array([token_ids], dtype=numpy.int32))
        next_token_id = int(logits[0].argmax())  # the first of equal highest scores, as torch.argmax picks
        token_ids.append(next_token_id)
        if next_token_id == END_OF_TRANSCRIPT_TOKEN_ID:
            break
    return token_ids
