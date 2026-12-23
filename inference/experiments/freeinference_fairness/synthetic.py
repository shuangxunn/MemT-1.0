"""Compact synthetic conversation prefixes for length-only request traces."""

from __future__ import annotations

from collections.abc import Iterable

Chunk = tuple[str, int | tuple[int, ...]]


def _chunk_length(chunk: Chunk) -> int:
    kind, value = chunk
    if kind == "fill":
        if type(value) is not int or value < 0:
            raise ValueError("fill chunk length must be a nonnegative integer")
        return value
    if kind == "tokens":
        if not isinstance(value, tuple) or any(
            type(token) is not int for token in value
        ):
            raise ValueError("token chunks must contain an integer tuple")
        return len(value)
    raise ValueError(f"unknown synthetic chunk kind: {kind}")


def _append(chunks: list[Chunk], chunk: Chunk) -> None:
    length = _chunk_length(chunk)
    if length == 0:
        return
    if chunk[0] == "fill" and chunks and chunks[-1][0] == "fill":
        chunks[-1] = ("fill", _chunk_length(chunks[-1]) + length)
    else:
        chunks.append(chunk)


def prefix_for_input(
    previous_context: Iterable[Chunk] | None,
    *,
    input_tokens: int,
    filler_token_id: int,
) -> tuple[list[int], list[Chunk], int]:
    """Build an exact-length prompt preserving all available prior turns.

    Later conversation prompts include the parent's full prompt and answer. We keep
    those compact token chunks and fill only the new suffix with a repeated
    ordinary token. Context-capped rows can remove the right tail of a prefix.
    """
    if type(input_tokens) is not int or input_tokens < 1:
        raise ValueError("input_tokens must be a positive integer")
    if type(filler_token_id) is not int or filler_token_id < 0:
        raise ValueError("filler_token_id must be a nonnegative integer")

    old_context = list(previous_context or ())
    old_length = sum(_chunk_length(chunk) for chunk in old_context)
    kept: list[Chunk] = []
    remaining = input_tokens
    for chunk in old_context:
        length = _chunk_length(chunk)
        if remaining <= 0:
            break
        take = min(length, remaining)
        if chunk[0] == "fill":
            _append(kept, ("fill", take))
        else:
            _append(kept, ("tokens", chunk[1][:take]))
        remaining -= take
    preserved = input_tokens - remaining
    _append(kept, ("fill", remaining))

    expanded = []
    for kind, value in kept:
        if kind == "fill":
            expanded.extend([filler_token_id] * value)
        else:
            expanded.extend(value)
    if len(expanded) != input_tokens:
        raise RuntimeError("synthetic prompt length does not match its target")
    return expanded, kept, max(0, old_length - preserved)


def next_context(
    input_chunks: Iterable[Chunk], output_ids: Iterable[int]
) -> list[Chunk]:
    """Append the actual generated response for the following conversation turn."""
    result: list[Chunk] = []
    for chunk in input_chunks:
        _append(result, chunk)
    tokens = tuple(output_ids)
    if any(type(token) is not int for token in tokens):
        raise ValueError("model output IDs must be integers")
    _append(result, ("tokens", tokens))
    return result
