"""
HPV Consensus Labeler for TCGA-CESC slides.

Provides three labeling modes:
- HPVPosNeg: Binary HPV presence vs absence
- A9vsA7: Phylogenetic clade classification
- E6Ratio: E6 transcript ratio regression
"""

import os
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd


class HPVLabelMode(Enum):
    """
    Label modes for HPV consensus classification.

    - HPVPosNeg: Binary classification of HPV presence versus absence.
      Slides labeled with any HPV genotype (denoted as strings like 'HPV16', 'HPV18', etc.)
      are treated as HPV-positive, while slides labeled with strings starting with 'negative'
      are treated as HPV-negative.

    - A9vsA7: Stratification of high-risk HPV into phylogenetic clades Alpha-9 (A9, HPV16-like)
      versus Alpha-7 (A7, HPV18-like). A9 includes {16, 31, 33, 35, 52, 58} and A7 includes
      {18, 39, 45, 59, 68, 70}. Class 0 = A9, Class 1 = A7.
      Slides with other HPV types or 'negative' labels are excluded.

    - E6Ratio: Regression task using the numeric column 'Ratio E6 unspliced/spliced [e6ratio]'.
      Returns log1p(ratio). The labeler exposes is_regression=True.
    """
    HPVPosNeg = "HPVPosNeg"
    A9vsA7 = "A9vsA7"
    E6Ratio = "E6Ratio"


class HPVConsensusLabeler:
    """Labeler for HPV consensus classification from TCGA-CESC metadata."""

    A9_TYPES = {"16", "31", "33", "35", "52", "58"}
    A7_TYPES = {"18", "39", "45", "59", "68", "70"}

    def __init__(self, mode: HPVLabelMode = HPVLabelMode.HPVPosNeg):
        code_dir = os.path.dirname(os.path.abspath(__file__))
        consensus_path = os.path.join(code_dir, 'data', 'hpv_consensus.csv')
        df = pd.read_csv(consensus_path)

        if 'id' in df.columns:
            df = df.dropna(subset=['id']).copy()
            df['id'] = df['id'].astype(str)
            df = df.set_index('id')

        self._consensus_df = df
        self.mode = mode

        if self.mode == HPVLabelMode.E6Ratio:
            self._label_column = 'Ratio E6 unspliced/spliced [e6ratio]'
            self.is_regression = True
        else:
            self._label_column = 'Final type (hierarchical)'
            self.is_regression = False

    def _extract_case_id(self, slide_id: Optional[str]) -> Optional[str]:
        """Extract TCGA case ID from slide ID."""
        if not slide_id or not isinstance(slide_id, str):
            return None
        parts = slide_id.split('-')
        if len(parts) < 3:
            return None
        return '-'.join(parts[:3])

    def _get_raw_label_for_case(self, case_id: str):
        """Get the raw label value for a case ID."""
        if self._label_column not in self._consensus_df.columns:
            return None
        if case_id not in self._consensus_df.index:
            return None

        row = self._consensus_df.loc[case_id]
        return row[self._label_column].iloc[0] if isinstance(row, pd.DataFrame) else row[self._label_column]

    def _convert_label_to_int(self, label) -> Optional[int]:
        """Convert raw label to integer class."""
        if pd.isna(label):
            return None

        if self.mode == HPVLabelMode.HPVPosNeg:
            if isinstance(label, str) and label.startswith('HPV'):
                return 1
            if isinstance(label, str) and label.startswith('negative'):
                return 0

        if self.mode == HPVLabelMode.A9vsA7:
            if isinstance(label, str) and label.startswith('HPV'):
                subtype = label[3:]
                if subtype in self.A9_TYPES:
                    return 0
                if subtype in self.A7_TYPES:
                    return 1

        if self.mode == HPVLabelMode.E6Ratio:
            raise ValueError("_convert_label_to_int called for regression mode")

        return None

    def get_label_from_id(self, slide_id: str):
        """Get the label for a slide ID."""
        case_id = self._extract_case_id(slide_id)
        if not case_id:
            return None

        raw_label = self._get_raw_label_for_case(case_id)
        if raw_label is None:
            return None

        if self.mode == HPVLabelMode.E6Ratio:
            try:
                value = float(raw_label)
            except Exception:
                return None
            return float(np.log1p(value))
        else:
            return self._convert_label_to_int(raw_label)

    def int_label_to_string(self, label_int: int) -> str:
        """Convert integer class label to human-readable string."""
        if self.is_regression:
            raise ValueError("int_label_to_string is only valid for classification modes")

        if self.mode == HPVLabelMode.HPVPosNeg:
            if label_int == 1:
                return "HPVPos"
            if label_int == 0:
                return "HPVNeg"
            raise ValueError(f"Invalid label {label_int} for {self.mode.value}")

        if self.mode == HPVLabelMode.A9vsA7:
            if label_int == 0:
                return "A9"
            if label_int == 1:
                return "A7"
            raise ValueError(f"Invalid label {label_int} for {self.mode.value}")

        raise ValueError(f"Unsupported mode {self.mode}")


__all__ = ["HPVConsensusLabeler", "HPVLabelMode"]
