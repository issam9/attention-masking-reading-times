"""
4D causal attention masking and word-level surprisal extraction for autoregressive LMs.
Masks only lexical subword tokens of selected words for strictly subsequent positions (q >= lex_end),
preventing intra-word subword self-masking and preserving punctuation / BOS attention sinks.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data.frequency import detokenize_zone
from src.data.word_features import get_words_for_condition


def build_4d_causal_mask(
    seq_len: int,
    masked_spans: List[Tuple[int, int]],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    mask_value: float = -10000.0,
) -> torch.Tensor:
    """
    Constructs a 4D causal attention mask of shape (1, 1, seq_len, seq_len).
    Each (lex_start, lex_end) span is masked for queries q >= lex_end (protecting token 0 BOS).
    """
    mask = torch.zeros((1, 1, seq_len, seq_len), device=device, dtype=dtype)
    causal = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
    mask[:, :, ~causal] = -10000.0

    for lex_start, lex_end in masked_spans:
        start_k = max(1, lex_start)
        if start_k < lex_end and lex_end < seq_len:
            mask[0, 0, lex_end:, start_k:lex_end] = mask_value

    return mask


def tokenize_story_words(tokenizer: Any, story_words: List[str]) -> Tuple[List[int], List[List[int]], List[Tuple[int, int]]]:
    """
    Tokenizes detokenized story zones with leading-space alignment after a BOS token.
    Returns:
        all_tokens: [bos_id, t_1, ..., t_N]
        word_spans: token index list per word (for summing whole-zone surprisal)
        lex_spans: (lex_start, lex_end) half-open lexical token range per word (excludes outer punctuation)
    """
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    unk_id = tokenizer.unk_token_id if tokenizer.unk_token_id is not None else bos_id

    all_tokens: List[int] = [bos_id]
    word_spans: List[List[int]] = []
    lex_spans: List[Tuple[int, int]] = []

    for i, raw_w in enumerate(story_words):
        w = detokenize_zone(raw_w)
        w_str = " " + w if i > 0 else w
        t_ids = tokenizer.encode(w_str, add_special_tokens=False) or [unk_id]

        start_pos = len(all_tokens)
        span = list(range(start_pos, start_pos + len(t_ids)))
        all_tokens.extend(t_ids)
        word_spans.append(span)

        alnum_pos = [
            pos for pos, tid in zip(span, t_ids)
            if any(ch.isalnum() for ch in tokenizer.decode([tid]))
        ]
        if alnum_pos:
            lex_spans.append((alnum_pos[0], alnum_pos[-1] + 1))
        else:
            lex_spans.append((start_pos, start_pos))

    return all_tokens, word_spans, lex_spans


def compute_story_surprisal(
    model: Any,
    tokenizer: Any,
    story_words: List[str],
    story_wordnums: List[int],
    masked_words_mask: Optional[np.ndarray],
    device: torch.device,
    max_context: Optional[int] = None,
    stride: int = 512,
    mask_value: float = -10000.0,
    pretokenized: Optional[Tuple[List[int], List[List[int]], List[Tuple[int, int]]]] = None,
) -> Tuple[List[Dict[str, Any]], float, int]:
    """
    Computes word-level surprisal (in bits) across a story under selective lexical attention masking.
    """
    if max_context is None:
        max_context = getattr(model.config, "max_position_embeddings", getattr(model.config, "n_positions", 1024))

    all_tokens, word_spans, lex_spans = pretokenized or tokenize_story_words(tokenizer, story_words)
    total_tokens = len(all_tokens)

    active_spans: List[Tuple[int, int]] = []
    if masked_words_mask is not None:
        for w_idx, is_masked in enumerate(masked_words_mask):
            if is_masked:
                s, e = lex_spans[w_idx]
                if e > s:
                    active_spans.append((s, e))

    all_log_probs = torch.zeros(total_tokens - 1, device=device, dtype=torch.float32)
    model_dtype = getattr(model, "dtype", torch.float32)

    start = 0
    prev_end = 1  # Target token indices [1 .. prev_end - 1] have been predicted
    while start < total_tokens - 1:
        end = min(start + max_context, total_tokens)
        chunk_len = end - start

        chunk_mask = torch.zeros((1, 1, chunk_len, chunk_len), device=device, dtype=model_dtype)
        causal = torch.tril(torch.ones((chunk_len, chunk_len), device=device, dtype=torch.bool))
        chunk_mask[:, :, ~causal] = -10000.0

        for lex_start, lex_end in active_spans:
            k_start = max(1, lex_start) - start
            k_end = min(lex_end, end) - start
            if k_end <= 0 or k_start >= chunk_len or k_start >= k_end:
                continue
            k_start = max(0, k_start)
            q_start = max(k_end, lex_end - start)
            if q_start < chunk_len:
                chunk_mask[0, 0, q_start:, k_start:k_end] = mask_value

        chunk_input = torch.tensor([all_tokens[start:end]], device=device, dtype=torch.long)
        with torch.no_grad():
            chunk_logits = model(chunk_input, attention_mask=chunk_mask).logits[0].float()
            chunk_lp = F.log_softmax(chunk_logits, dim=-1)

        pred_start = max(0, prev_end - start - 1)
        c_positions = torch.arange(pred_start, chunk_len - 1, device=device)
        target_ids = chunk_input[0, pred_start + 1 : chunk_len]
        all_log_probs[start + pred_start : end - 1] = chunk_lp[c_positions, target_ids]

        prev_end = end
        if end == total_tokens:
            break
        start += stride

    token_surprisals = (-all_log_probs / np.log(2.0)).cpu().numpy()
    total_token_bits = float(token_surprisals.sum())
    total_tokens_evaluated = len(token_surprisals)

    records = []
    for i, w in enumerate(story_words):
        span = word_spans[i]
        word_surp = float(sum(token_surprisals[t_pos - 1] for t_pos in span))
        records.append({
            "wordnum": story_wordnums[i],
            "word": detokenize_zone(w),
            "n_tokens": len(span),
            "surprisal": word_surp,
            "is_masked_word": bool(masked_words_mask[i]) if masked_words_mask is not None else False,
        })

    return records, total_token_bits, total_tokens_evaluated


def extract_condition_surprisals(
    model: Any,
    tokenizer: Any,
    df_features: pd.DataFrame,
    condition: str,
    device: torch.device,
    tokenized_cache: Optional[Dict[int, Tuple[List[int], List[List[int]], List[Tuple[int, int]]]]] = None,
    mask_value: float = -10000.0,
) -> Dict[str, Any]:
    """Runs forward-pass surprisal extraction across all stories for a given attention-masking condition."""
    total_words_masked = 0
    total_words_processed = 0
    total_lex_tokens_masked = 0
    total_lex_tokens = 0
    total_token_bits = 0.0
    total_tokens_count = 0
    word_surprisals: Dict[Tuple[int, int], float] = {}
    records_all: List[Dict[str, Any]] = []

    for story_id, grp in df_features.groupby("story_id"):
        grp = grp.sort_values("wordnum").reset_index(drop=True)
        words = grp["word"].astype(str).tolist()
        wordnums = grp["wordnum"].tolist()

        pretok = (
            tokenized_cache[story_id]
            if tokenized_cache is not None and story_id in tokenized_cache
            else tokenize_story_words(tokenizer, words)
        )
        _, _, lex_spans = pretok
        lex_counts = np.array([e - s for s, e in lex_spans], dtype=int)

        if condition == "unmasked":
            mask_arr = np.zeros(len(words), dtype=bool)
        else:
            mask_arr = get_words_for_condition(grp, condition).values

        total_words_masked += int(mask_arr.sum())
        total_words_processed += len(words)
        total_lex_tokens_masked += int(lex_counts[mask_arr].sum())
        total_lex_tokens += int(lex_counts.sum())

        story_records, story_bits, story_tokens = compute_story_surprisal(
            model=model,
            tokenizer=tokenizer,
            story_words=words,
            story_wordnums=wordnums,
            masked_words_mask=mask_arr,
            device=device,
            pretokenized=pretok,
            mask_value=mask_value,
        )
        total_token_bits += story_bits
        total_tokens_count += story_tokens

        for rec in story_records:
            rec["story_id"] = story_id
            word_surprisals[(story_id, rec["wordnum"])] = rec["surprisal"]
            records_all.append(rec)

    ppl = 2.0 ** (total_token_bits / max(1, total_tokens_count))
    return {
        "records": records_all,
        "word_surprisals": word_surprisals,
        "perplexity": ppl,
        "mean_surprisal": float(np.mean(list(word_surprisals.values()))),
        "words_masked": total_words_masked,
        "words_processed": total_words_processed,
        "pct_masked": (total_words_masked / max(1, total_words_processed)) * 100.0,
        "tokens_masked": total_lex_tokens_masked,
        "pct_tokens_masked": (total_lex_tokens_masked / max(1, total_lex_tokens)) * 100.0,
    }
