# Copyright 2026
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _split_csv(v: Optional[str]) -> list[str]:
    if not v:
        return []
    return [x.strip() for x in v.split(",") if x.strip()]


@dataclass(frozen=True)
class ChainMapRow:
    pdb: str
    chain: str
    model: str
    config_variant: str
    config_file: str

    ref_peptide_chains: list[str]
    model_peptide_chains: list[str]
    ref_receptor_chains: list[str]
    model_receptor_chains: list[str]
    ref_ligand_chains: list[str]
    model_ligand_chains: list[str]
    ref_all_chains: list[str]
    model_all_chains: list[str]

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> "ChainMapRow":
        return cls(
            pdb=row["pdb"].strip().upper(),
            chain=row["chain"].strip(),
            model=row["model"].strip(),
            config_variant=row.get("config_variant", "").strip(),
            config_file=row.get("config_file", "").strip(),
            ref_peptide_chains=_split_csv(row.get("ref_peptide_chains", "")),
            model_peptide_chains=_split_csv(row.get("model_peptide_chains", "")),
            ref_receptor_chains=_split_csv(row.get("ref_receptor_chains", "")),
            model_receptor_chains=_split_csv(row.get("model_receptor_chains", "")),
            ref_ligand_chains=_split_csv(row.get("ref_ligand_chains", "")),
            model_ligand_chains=_split_csv(row.get("model_ligand_chains", "")),
            ref_all_chains=_split_csv(row.get("ref_all_chains", "")),
            model_all_chains=_split_csv(row.get("model_all_chains", "")),
        )


class ChainMapLookup:
    def __init__(self, csv_path: Path | str):
        self.csv_path = Path(csv_path)
        self.rows: list[ChainMapRow] = []
        with self.csv_path.open(newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                self.rows.append(ChainMapRow.from_csv_row(row))

    def find(
        self,
        pdb: str,
        chain: str,
        model: str,
        config_variant: str = "",
    ) -> Optional[ChainMapRow]:
        pdb = pdb.upper()
        model = model.strip()
        config_variant = (config_variant or "").strip()

        for row in self.rows:
            if (
                row.pdb == pdb
                and row.chain == chain
                and row.model == model
                and row.config_variant == config_variant
            ):
                return row
        return None