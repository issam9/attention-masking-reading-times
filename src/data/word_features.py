"""
Word-level linguistic feature extraction for Natural Stories.
Joins Universal Dependencies parses, POS tags, dependency roles, wordfreq log-frequencies,
and Brysbaert et al. (2014) concreteness ratings across all 25 masking conditions.
"""

import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PUNCT_TAGS = {",", ".", ":", "``", "''", "-LRB-", "-RRB-", "HYPH", "punct", "SYM", "POS"}

CONDITION_COLUMNS: Dict[str, str] = {
    "content_words": "is_content",
    "function_words": "is_function",
    "nouns": "is_noun",
    "common_nouns": "is_common_noun",
    "proper_nouns": "is_proper_noun",
    "verbs": "is_verb",
    "lexical_verbs": "is_lexical_verb",
    "aux_verbs": "is_aux_verb",
    "adjectives": "is_adjective",
    "adverbs": "is_adverb",
    "pronouns": "is_pronoun",
    "determiners": "is_determiner",
    "prepositions": "is_preposition",
    "conjunctions": "is_conjunction",
    "syntactic_roots": "is_root",
    "syntactic_heads": "is_head",
    "subjects": "is_subject",
    "objects": "is_object",
    "modifiers": "is_modifier",
    "shallow_tree": "is_shallow_tree",
    "deep_tree": "is_deep_tree",
    "rare_words": "is_rare",
    "frequent_words": "is_frequent",
    "concrete_words": "is_concrete",
    "abstract_words": "is_abstract",
    "pos_top3": "is_pos_top3",
}


def map_universal_pos(pos: str, deprel: str) -> str:
    """Maps Penn Treebank POS tag and UD dependency relation to Universal POS."""
    pos = str(pos).upper().strip()
    if pos in ("NN", "NNS"):
        return "NOUN"
    if pos in ("NNP", "NNPS"):
        return "PROPN"
    if pos.startswith("VB"):
        return "AUX" if deprel in ("aux", "auxpass", "cop") else "VERB"
    if pos == "MD":
        return "AUX"
    if pos.startswith("JJ"):
        return "ADJ"
    if pos.startswith("RB") or pos == "WRB":
        return "ADV"
    if pos in ("PRP", "PRP$", "WP", "WP$"):
        return "PRON"
    if pos in ("DT", "WDT", "PDT"):
        return "DET"
    if pos == "IN":
        return "SCONJ" if deprel in ("mark", "advcl") else "ADP"
    if pos == "CC":
        return "CCONJ"
    if pos == "CD":
        return "NUM"
    if pos in ("RP", "TO", "POS"):
        return "PART"
    if pos in PUNCT_TAGS:
        return "PUNCT"
    return "OTHER"


def parse_conllx_file(conllx_path: str) -> pd.DataFrame:
    """Extracts UD syntactic features per (story_id, wordnum) from stories-aligned.conllx."""
    if not os.path.exists(conllx_path):
        raise FileNotFoundError(f"CoNLL-X parse file not found at: {conllx_path}")

    sentences: List[List[List[str]]] = []
    curr_sent: List[List[str]] = []
    with open(conllx_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                if curr_sent:
                    sentences.append(curr_sent)
                    curr_sent = []
            else:
                curr_sent.append(line.split("\t"))
    if curr_sent:
        sentences.append(curr_sent)

    records: List[Dict[str, Any]] = []
    for s_idx, sent in enumerate(sentences):
        head_map: Dict[int, int] = {}
        dep_children: Dict[int, List[int]] = defaultdict(list)
        for tok in sent:
            tid, cpos, hid, deprel = int(tok[0]), tok[3], int(tok[6]), tok[7]
            head_map[tid] = hid
            if hid != 0 and deprel != "punct" and cpos not in PUNCT_TAGS:
                dep_children[hid].append(tid)

        depth_map: Dict[int, int] = {}
        for tid in head_map:
            curr, depth, visited = tid, 0, set()
            while curr != 0 and curr in head_map and curr not in visited:
                visited.add(curr)
                curr = head_map[curr]
                depth += 1
            depth_map[tid] = max(0, depth - 1)

        word_tokens: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
        for tok in sent:
            pdep = tok[9] if len(tok) > 9 else ""
            if "TokenId=" not in pdep:
                continue
            m = re.match(r"^(\d+)\.(\d+)(?:\.(.+))?$", pdep.split("TokenId=")[1].split()[0])
            if m:
                tid = int(tok[0])
                word_tokens[(int(m.group(1)), int(m.group(2)))].append({
                    "form": tok[1],
                    "cpos": tok[3],
                    "deprel": tok[7],
                    "depth": depth_map[tid],
                    "num_dependents": len(dep_children[tid]),
                })

        sent_keys = list(word_tokens.keys())
        for w_idx, (sid, wnum) in enumerate(sent_keys):
            toks = word_tokens[(sid, wnum)]
            non_punct = [t for t in toks if t["cpos"] not in PUNCT_TAGS and t["deprel"] != "punct"]
            prim = min(non_punct, key=lambda t: t["depth"]) if non_punct else toks[0]
            records.append({
                "story_id": sid,
                "wordnum": wnum,
                "form_lemma": prim["form"],
                "pos": prim["cpos"],
                "upos": map_universal_pos(prim["cpos"], prim["deprel"]),
                "deprel": prim["deprel"],
                "tree_depth": prim["depth"],
                "num_dependents": prim["num_dependents"],
                "is_head": prim["num_dependents"] > 0,
                "sent_id": s_idx,
                "sent_word_idx": w_idx,
                "sent_length": len(sent_keys),
            })

    return pd.DataFrame(records)


def load_brysbaert_concreteness(concreteness_path: str) -> Dict[str, float]:
    """Loads Brysbaert et al. (2014) concreteness ratings (1.0 - 5.0)."""
    if not concreteness_path or not os.path.exists(concreteness_path):
        return {}
    df_b = pd.read_csv(concreteness_path)
    word_col = next(c for c in ("Word", "word") if c in df_b.columns)
    conc_col = next(c for c in ("Conc.M", "conc_m", "concreteness") if c in df_b.columns)
    out: Dict[str, float] = {}
    for w, val in zip(df_b[word_col], df_b[conc_col]):
        try:
            out[str(w).strip().lower()] = float(val)
        except (ValueError, TypeError):
            continue
    return out


def build_word_feature_table(
    conllx_path: str = "data/naturalstories/parses/ud/stories-aligned.conllx",
    frequencies_path: str = "data/naturalstories/natural_stories_frequencies.csv",
    concreteness_path: Optional[str] = "data/brysbaert_concreteness.csv",
    output_path: Optional[str] = "data/naturalstories/word_features.csv",
) -> pd.DataFrame:
    """Builds the master word feature table across all 25 linguistic conditions."""
    df_syntax = parse_conllx_file(conllx_path)
    df_freq = pd.read_csv(frequencies_path)
    df = pd.merge(df_syntax, df_freq, on=["story_id", "wordnum"], how="inner")
    if df.empty:
        raise ValueError("Merged syntax and frequency table is empty.")

    # Detokenize surface word if frequencies CSV came from an older run
    df["word"] = df["word"].astype(str).map(lambda s: "".join(s.split()))

    df["is_content"] = df["upos"].isin({"NOUN", "PROPN", "VERB", "ADJ", "ADV"})
    df["is_function"] = (~df["is_content"]) & (df["upos"] != "PUNCT")

    df["is_noun"] = df["upos"].isin({"NOUN", "PROPN"})
    df["is_common_noun"] = df["pos"].isin({"NN", "NNS"})
    df["is_proper_noun"] = df["pos"].isin({"NNP", "NNPS"})
    df["is_verb"] = df["upos"].isin({"VERB", "AUX"})
    df["is_lexical_verb"] = (df["upos"] == "VERB") & (~df["deprel"].isin({"aux", "auxpass", "cop"}))
    df["is_aux_verb"] = (df["upos"] == "AUX") | df["deprel"].isin({"aux", "auxpass", "cop"}) | (df["pos"] == "MD")
    df["is_adjective"] = df["upos"] == "ADJ"
    df["is_adverb"] = df["upos"] == "ADV"
    df["is_pronoun"] = df["upos"] == "PRON"
    df["is_determiner"] = df["upos"] == "DET"
    df["is_preposition"] = (df["upos"] == "ADP") | ((df["pos"] == "IN") & (df["deprel"] == "case"))
    df["is_conjunction"] = df["upos"].isin({"CCONJ", "SCONJ"})
    df["is_pos_top3"] = df["is_determiner"] | df["is_preposition"] | df["is_adjective"]

    df["is_root"] = df["deprel"] == "root"
    df["is_subject"] = df["deprel"].isin({"nsubj", "nsubjpass", "csubj", "csubjpass"})
    df["is_object"] = df["deprel"].isin({"dobj", "iobj", "obj"})
    df["is_modifier"] = df["deprel"].isin({"amod", "advmod", "nmod", "advcl"})

    df["is_shallow_tree"] = df["tree_depth"] <= 1
    df["is_deep_tree"] = df["tree_depth"] >= 4

    df["is_rare"] = df["freq"] <= df["freq"].quantile(0.20)
    df["is_frequent"] = df["freq"] >= df["freq"].quantile(0.80)

    conc_dict = load_brysbaert_concreteness(concreteness_path) if concreteness_path else {}
    if conc_dict:
        surf = df["word"].str.lower().str.replace(r"'s$", "", regex=True).str.replace(r"[^a-z0-9]", "", regex=True)
        lemm = df["form_lemma"].astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
        conc = surf.map(conc_dict).fillna(lemm.map(conc_dict))
        df["concreteness"] = conc
        # Restrict concreteness/abstractness to open-class content words (exclude closed-class function words)
        df["is_concrete"] = df["is_content"] & (conc >= 4.0)
        df["is_abstract"] = df["is_content"] & (conc <= 2.5)
    else:
        df["concreteness"] = np.nan
        df["is_concrete"] = False
        df["is_abstract"] = False

    df = df.sort_values(["story_id", "wordnum"]).reset_index(drop=True)
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        df.to_csv(output_path, index=False)
    return df


def get_mask_condition_names() -> List[str]:
    return list(CONDITION_COLUMNS.keys())


def get_words_for_condition(df_features: pd.DataFrame, condition: str) -> pd.Series:
    if condition not in CONDITION_COLUMNS:
        raise ValueError(f"Unknown condition '{condition}'. Supported: {list(CONDITION_COLUMNS)}")
    return df_features[CONDITION_COLUMNS[condition]].fillna(False).astype(bool)
