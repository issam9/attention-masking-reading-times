import os
import re
from typing import Tuple
import numpy as np
import pandas as pd

PUNCT_STRIP = ".,;:!?\"'()[]-"


def detokenize_zone(word: str) -> str:
    """Removes Penn Treebank internal whitespace from a Natural Stories screen zone."""
    return "".join(str(word).split())


def extract_word_frequency(word: str, lang: str = "en") -> Tuple[float, float, float, float]:
    """
    Looks up word frequency via wordfreq on a detokenized surface form.
    Returns: (freq, log_freq_base2, zipf_freq, unigram_surp_bits)
    """
    import wordfreq

    w = re.sub(r"^[^\w]+|[^\w]+$", "", detokenize_zone(word))

    for candidate in (w, re.sub(r"'?s$", "", w, flags=re.I), re.sub(r"[^a-zA-Z0-9]", "", w)):
        if not candidate:
            continue
        wf = wordfreq.word_frequency(candidate, lang)
        if wf > 0:
            log_f = float(np.log2(wf))
            return wf, log_f, float(wordfreq.zipf_frequency(candidate, lang)), -log_f

    min_prob = 1e-9
    log_f = float(np.log2(min_prob))
    return min_prob, log_f, 0.0, -log_f


def process_natural_stories_frequencies(
    input_file: str = "data/naturalstories/words.tsv",
    output_path: str = "data/naturalstories/natural_stories_frequencies.csv",
    lang: str = "en",
) -> pd.DataFrame:
    """Computes clean surface words, log-frequencies (wordfreq), lengths, and 2-word spillover lags."""
    df_in = pd.read_csv(
        input_file, sep="\t", header=None, names=["word_code", "raw_word"], keep_default_na=False
    )
    parts = df_in["word_code"].str.split(".", expand=True)
    df_in["story_id"] = parts[0].astype(int)
    df_in["wordnum"] = parts[1].astype(int)
    df_in = df_in[parts[2] == "whole"].sort_values(["story_id", "wordnum"]).reset_index(drop=True)

    records = []
    for row in df_in.itertuples(index=False):
        clean_w = detokenize_zone(row.raw_word)
        wf, log_f, zipf, surp = extract_word_frequency(clean_w, lang=lang)
        word_len = max(1, len(clean_w.strip(PUNCT_STRIP)))
        records.append({
            "story_id": row.story_id,
            "wordnum": row.wordnum,
            "word": clean_w,
            "freq": wf,
            "log_freq": log_f,
            "zipf_freq": zipf,
            "unigram_surp": surp,
            "len": word_len,
        })

    out = pd.DataFrame(records).sort_values(["story_id", "wordnum"]).reset_index(drop=True)
    for col in ("log_freq", "unigram_surp", "len"):
        out[f"prev_{col}"] = out.groupby("story_id")[col].shift(1)
        out[f"prev2_{col}"] = out.groupby("story_id")[col].shift(2)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    out.to_csv(output_path, index=False)
    return out
