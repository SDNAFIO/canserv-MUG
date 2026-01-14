from __future__ import annotations

import argparse
from importlib import resources
from pathlib import Path
import random
from typing import Callable

import pandas as pd

import patho_ml_lib.datasets.tcga.splits as tcga_splits_pkg

LABEL_COLUMN = "Final type (hierarchical)"
TRAIN_FRACTION = 0.8
RANDOM_SEED = 2025
TRAIN_SPLIT_FILENAME = "TCGA-CESC_train.csv"
TEST_SPLIT_FILENAME = "TCGA-CESC_test.csv"
SPLITS_DIR = Path(tcga_splits_pkg.__file__).resolve().parent
NEGATIVE_LABEL = "negative"
ID_COLUMN = "id"


def _load_csv(package: str, filename: str, reader: Callable[..., pd.DataFrame] = pd.read_csv) -> pd.DataFrame:
    package_root = resources.files(package)
    resource = package_root / filename

    if not resource.is_file():
        raise FileNotFoundError(f"Resource {filename} not found in {package}")

    with resources.as_file(resource) as resource_path:
        return reader(resource_path)


def load_tcga_split(filename: str = "TCGA-CESC_all.csv") -> pd.DataFrame:
    return _load_csv("patho_ml_lib.datasets.tcga.splits", filename)


def load_hpv_consensus() -> pd.DataFrame:
    return _load_csv("patho_ml_lib.datasets.tcga.metadata", "hpv_consensus.csv")


def add_case_id(df: pd.DataFrame, id_column: str = ID_COLUMN) -> pd.DataFrame:
    df = df.copy()
    df["case_id"] = df[id_column].str.split("-").str[:3].str.join("-")
    return df


def align_ids(split_df: pd.DataFrame, consensus_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return add_case_id(split_df), add_case_id(consensus_df)


def compute_overlap_stats(split_df: pd.DataFrame, consensus_df: pd.DataFrame) -> dict[str, float]:
    tcga_wsis = set(split_df["case_id"].dropna())
    available_hpv_status = set(consensus_df["case_id"].dropna())

    intersection = tcga_wsis & available_hpv_status
    tcga_wsis_covered = len(intersection) / len(tcga_wsis) if tcga_wsis else 0.0
    hpv_status_covered = len(intersection) / len(available_hpv_status) if available_hpv_status else 0.0

    return {
        "tcga_wsis": len(tcga_wsis),
        "available_hpv_status": len(available_hpv_status),
        "tcga_wsis_with_hpv_status": tcga_wsis_covered,
        "hpv_status_with_tcga_wsis": hpv_status_covered,
    }


def summarize_case_counts(df: pd.DataFrame) -> pd.Series:
    case_counts = df["case_id"].value_counts()
    return case_counts.value_counts().sort_index()


def summarize_label_counts(
    tcga_df: pd.DataFrame,
    consensus_df: pd.DataFrame,
    label_column: str = LABEL_COLUMN,
    require_case_id: bool = False,
) -> pd.Series:
    working_df = tcga_df.copy()

    if "case_id" not in working_df.columns:
        if require_case_id:
            raise ValueError("Input dataframe must contain 'case_id' column for label summarization")
        working_df = add_case_id(working_df)

    if label_column not in working_df.columns:
        working_df = working_df.merge(
            consensus_df[["case_id", label_column]], on="case_id", how="left"
        )

    labels = working_df[label_column].fillna("unknown")
    return labels.value_counts().sort_index()


def stratified_case_split(
    tcga_df: pd.DataFrame,
    consensus_df: pd.DataFrame,
    negative_label: str = NEGATIVE_LABEL,
    train_fraction: float = TRAIN_FRACTION,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, set[str], set[str]]:
    merged = tcga_df.copy()
    if LABEL_COLUMN not in merged.columns:
        merged = merged.merge(
            consensus_df[["case_id", LABEL_COLUMN]], on="case_id", how="left"
        )

    unlabeled_df = merged[merged[LABEL_COLUMN].isna()].copy()
    merged = merged.dropna(subset=[LABEL_COLUMN]).copy()

    rng = random.Random(seed)

    case_label = merged.groupby("case_id")[LABEL_COLUMN].agg(lambda s: s.mode().iat[0] if not s.mode().empty else "unknown")
    case_slide_counts = merged.groupby("case_id")[ID_COLUMN].count()

    case_info = pd.DataFrame({
        "label": case_label,
        "slide_count": case_slide_counts,
    })

    positives = case_info[case_info["label"] != negative_label]
    negatives = case_info[case_info["label"] == negative_label]

    def select_cases(group: pd.DataFrame) -> tuple[set[str], set[str]]:
        if group.empty:
            return set(), set()

        case_ids = list(group.index)
        rng.shuffle(case_ids)

        total_slides = group["slide_count"].sum()
        target_train_slides = int(round(total_slides * train_fraction))

        selected: list[str] = []
        selected_slide_count = 0

        for case_id in case_ids:
            if selected_slide_count < target_train_slides:
                selected.append(case_id)
                selected_slide_count += int(group.loc[case_id, "slide_count"])
            else:
                break

        if not selected:
            selected.append(case_ids[0])

        remaining = [case for case in case_ids if case not in selected]

        if not remaining and len(case_ids) > 1:
            moved_case = selected.pop()
            remaining.append(moved_case)

        return set(selected), set(remaining)

    pos_train, pos_test = select_cases(positives)
    neg_train, neg_test = select_cases(negatives)

    train_cases = pos_train | neg_train
    test_cases = pos_test | neg_test

    train_df = merged[merged["case_id"].isin(train_cases)][[ID_COLUMN, "case_id", LABEL_COLUMN]].copy()
    test_df = merged[merged["case_id"].isin(test_cases)][[ID_COLUMN, "case_id", LABEL_COLUMN]].copy()

    train_df = train_df.sort_values(ID_COLUMN).reset_index(drop=True)
    test_df = test_df.sort_values(ID_COLUMN).reset_index(drop=True)

    return train_df, test_df, case_info, train_cases, test_cases, unlabeled_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Check TCGA annotations")
    parser.add_argument("--show", action="store_true", help="Print the first few rows of each table")
    args = parser.parse_args()

    tcga_all_df = load_tcga_split("TCGA-CESC_all.csv")
    tcga_ffpe_df = load_tcga_split("TCGA-CESC_ffpe.csv")
    tcga_non_ffpe_df = load_tcga_split("TCGA-CESC_non_ffpe.csv")
    hpv_df = load_hpv_consensus()

    tcga_all_df, hpv_df = align_ids(tcga_all_df, hpv_df)
    tcga_ffpe_df = add_case_id(tcga_ffpe_df)
    tcga_non_ffpe_df = add_case_id(tcga_non_ffpe_df)

    stats = compute_overlap_stats(tcga_all_df, hpv_df)

    ffpe_cases = set(tcga_ffpe_df["case_id"].dropna())
    non_ffpe_cases = set(tcga_non_ffpe_df["case_id"].dropna())
    case_summary = summarize_case_counts(tcga_all_df)
    label_summary = summarize_label_counts(tcga_all_df, hpv_df)

    train_df, test_df, case_info, train_cases, test_cases, unlabeled_df = stratified_case_split(tcga_all_df, hpv_df)

    train_counts = summarize_label_counts(train_df, hpv_df)
    test_counts = summarize_label_counts(test_df, hpv_df)

    train_path = SPLITS_DIR / TRAIN_SPLIT_FILENAME
    test_path = SPLITS_DIR / TEST_SPLIT_FILENAME

    train_df[[ID_COLUMN]].to_csv(train_path, index=False)
    test_df[[ID_COLUMN]].to_csv(test_path, index=False)

    total_slides = len(tcga_all_df) - len(unlabeled_df)
    train_slides = len(train_df)
    test_slides = len(test_df)
    train_fraction_actual = train_slides / total_slides if total_slides else 0.0

    total_cases = len(case_info)
    train_case_count = len(train_cases)
    test_case_count = len(test_cases)

    train_negative = train_counts.get(NEGATIVE_LABEL, 0)
    test_negative = test_counts.get(NEGATIVE_LABEL, 0)
    train_positive = train_slides - train_negative
    test_positive = test_slides - test_negative
    positive_label_fraction = train_positive / (train_positive + test_positive) if (train_positive + test_positive) else 0.0
    negative_label_fraction = train_negative / (train_negative + test_negative) if (train_negative + test_negative) else 0.0

    print(f"Loaded TCGA-CESC split with shape {tcga_all_df.shape}")
    print(f"Loaded HPV consensus table with shape {hpv_df.shape}")
    print(
        "Overlap stats:"
        f"\n  TCGA WSIs: {stats['tcga_wsis']}"
        f"\n  Available HPV status: {stats['available_hpv_status']}"
        f"\n  Fraction TCGA WSIs with HPV status: {stats['tcga_wsis_with_hpv_status']:.2%}"
        f"\n  Fraction available HPV status with TCGA WSIs: {stats['hpv_status_with_tcga_wsis']:.2%}"
    )
    print(
        "Split composition:"
        f"\n  FFPE WSIs: {len(tcga_ffpe_df)} (unique cases: {len(ffpe_cases)})"
        f"\n  Non-FFPE WSIs: {len(tcga_non_ffpe_df)} (unique cases: {len(non_ffpe_cases)})"
    )
    print("Case summary (number of WSIs per case -> count of cases):")
    for wsi_count, case_count in case_summary.items():
        print(f"  {wsi_count}: {case_count}")

    print("Label summary (HPV type -> count of TCGA WSIs):")
    for label, count in label_summary.items():
        print(f"  {label}: {count}")

    print("\nNew split files written:")
    print(f"  Train: {train_path} ({train_slides} WSIs, {train_case_count} cases)")
    print(f"  Test:  {test_path} ({test_slides} WSIs, {test_case_count} cases)")

    print(
        "Split summary:"
        f"\n  Train fraction (slides): {train_fraction_actual:.2%}"
        f"\n  Train positives: {train_positive} slides"
        f"\n  Train negatives: {train_negative} slides"
        f"\n  Test positives: {test_positive} slides"
        f"\n  Test negatives: {test_negative} slides"
        f"\n  Positive slide fraction in train: {positive_label_fraction:.2%}"
        f"\n  Negative slide fraction in train: {negative_label_fraction:.2%}"
    )

    print("Label distribution in train set:")
    for label, count in train_counts.items():
        print(f"  {label}: {count}")

    print("Label distribution in test set:")
    for label, count in test_counts.items():
        print(f"  {label}: {count}")

    if not unlabeled_df.empty:
        print(f"\nExcluded {len(unlabeled_df)} WSIs without assigned HPV label from train/test splits.")

    if args.show:
        print("\nTCGA-CESC split head:")
        print(tcga_all_df.head())

        print("\nHPV consensus head:")
        print(hpv_df.head())


if __name__ == "__main__":
    main()

