"""Inference-only compatibility for frozen protocol preprocessor artifacts.

The checked-in preprocessors were serialized when ``ProtocolPreprocessor``
lived in the training/search module.  The Docker image copies this file to
that legacy module path so joblib can deserialize the artifacts without
shipping the training implementation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


CORE_PLUS_PROTOCOL_FEATURE_SET = "core_plus_protocol"
PROTOCOL_NUMERIC_COLUMNS = (
    "ambient_temperature_c",
    "discharge_current_a",
    "cutoff_voltage_v",
)
PROTOCOL_CATEGORICAL_COLUMNS = ("discharge_profile_type",)


class ProtocolPreprocessor:
    """Transform with statistics already fitted into a frozen artifact."""

    missing_token = "__missing__"

    def transform(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Transform rows without fitting or expanding the vocabulary."""
        if not getattr(self, "_fitted", False) or self.scaler is None:
            raise RuntimeError("ProtocolPreprocessor must be fitted first")
        missing = sorted(set(self.input_feature_order).difference(rows.columns))
        if missing:
            raise ValueError(
                "inference rows are missing protocol preprocessing columns: "
                + ", ".join(missing)
            )

        numeric = rows.loc[:, self.numeric_input_features].apply(
            pd.to_numeric, errors="coerce"
        )
        transformed = pd.DataFrame(index=rows.index)
        for name in self.numeric_input_features:
            transformed[name] = numeric[name].fillna(
                self.numeric_medians[name]
            )

        if self.feature_set == CORE_PLUS_PROTOCOL_FEATURE_SET:
            for name in PROTOCOL_NUMERIC_COLUMNS:
                transformed[f"{name}__missing"] = numeric[name].isna().astype(
                    float
                )
            for name in PROTOCOL_CATEGORICAL_COLUMNS:
                values = rows[name].astype("string").fillna(self.missing_token)
                for category in self.categorical_vocabulary[name]:
                    transformed[f"{name}={category}"] = (
                        values.eq(category).astype(float)
                    )

        transformed = transformed.reindex(
            columns=self.transformed_feature_order, fill_value=0.0
        )
        scaled_values = self.scaler.transform(
            transformed.loc[:, self.scaled_feature_order]
        )
        result = pd.DataFrame(
            scaled_values,
            columns=self.scaled_feature_order,
            index=rows.index,
        )
        categorical_feature_order = [
            column
            for column in self.transformed_feature_order
            if column not in self.scaled_feature_order
        ]
        for column in categorical_feature_order:
            result[column] = transformed[column].to_numpy(dtype=float)
        return result.loc[:, self.transformed_feature_order]
