import os
import numpy as np
import pandas as pd


def prepare_natural_stories_splits(
    rts_file_path: str,
    freq_file_path: str,
    output_dir: str = "data/naturalstories/processed_subsets",
    min_rt: float = 100.0,
    max_rt: float = 3000.0,
    min_correct_answers: int = 3,
):
    """
    Filters Natural Stories RTs and partitions (subject, sentence) trials into
    disjoint Exploratory and Held-Out splits via a Latin-square checkerboard hash.
    """
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(rts_file_path):
        raise FileNotFoundError(f"Could not find reading time file at {rts_file_path}")

    df_human = pd.read_csv(rts_file_path, sep="\t")
    df_human.columns = [str(c).lower().strip() for c in df_human.columns]
    df_human = df_human.rename(columns={"workerid": "subject_id", "item": "story_id", "zone": "wordnum"})

    if "correct" in df_human.columns:
        df_human = df_human[df_human["correct"] > min_correct_answers].copy()

    df_human["rt"] = pd.to_numeric(df_human["rt"], errors="coerce")
    df_human = df_human.dropna(subset=["rt"])
    df_human = df_human[(df_human["rt"] >= min_rt) & (df_human["rt"] <= max_rt)].copy()
    df_human["log_rt"] = np.log(df_human["rt"])
    df_human = df_human.drop(columns=["word"], errors="ignore")

    # Compute true sentence positions on the full story text BEFORE merging RT-filtered rows
    df_base = pd.read_csv(freq_file_path).sort_values(["story_id", "wordnum"]).reset_index(drop=True)
    is_eos = df_base["word"].astype(str).str.contains(r'[.?!]["\']?$', regex=True)
    new_sent = is_eos.groupby(df_base["story_id"]).shift(1, fill_value=True)
    df_base["sentence_id"] = new_sent.cumsum()
    df_base["word_pos_in_sent"] = df_base.groupby("sentence_id").cumcount()
    df_base["last_pos_in_sent"] = df_base.groupby("sentence_id")["word_pos_in_sent"].transform("max")

    df_merged = pd.merge(df_human, df_base, on=["story_id", "wordnum"], how="inner")
    df_merged = df_merged[
        (df_merged["word_pos_in_sent"] > 0) & (df_merged["word_pos_in_sent"] < df_merged["last_pos_in_sent"])
    ].copy()

    subj_idx = pd.factorize(df_merged["subject_id"])[0]
    sent_idx = pd.factorize(df_merged["sentence_id"])[0]
    is_even = (subj_idx + sent_idx) % 2 == 0

    drop_cols = ["last_pos_in_sent"]
    df_exploratory = df_merged[~is_even].drop(columns=drop_cols)
    df_heldout = df_merged[is_even].drop(columns=drop_cols)

    exploratory_path = os.path.join(output_dir, "natural_stories_exploratory.csv")
    heldout_path = os.path.join(output_dir, "natural_stories_heldout.csv")
    df_exploratory.to_csv(exploratory_path, index=False)
    df_heldout.to_csv(heldout_path, index=False)
    print(f"Saved exploratory ({len(df_exploratory)} rows) and heldout ({len(df_heldout)} rows) to {output_dir}")
    return exploratory_path, heldout_path
