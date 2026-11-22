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
from pathlib import Path
import numpy as np
from pxmeter.chain_map import ChainMapLookup
from pxmeter.data.struct import Structure


def _load_clean_structure(cif: Path | str, is_ref: bool) -> Structure:
    struct = Structure.from_mmcif(
        mmcif=cif,
        model=1,
        altloc="first",
        assembly_id=None,
        include_bonds=True,
    )
    struct.reset_entity_poly_by_atom_array()
    struct = struct.clean_structure(
        mse_to_met=True,
        modified_arg_atom_naming=True,
        remove_water=True,
        remove_hydrogens=True,
        remove_element_x=True,
        remove_crystallization_aids=is_ref,
    )
    return struct


def _residue_keys(struct: Structure):
    return [
        (
            str(struct.uni_chain_id[i]),
            int(struct.atom_array.res_id[i]),
            str(struct.atom_array.res_name[i]),
        )
        for i in range(len(struct.atom_array))
    ]


def _atom_keys(struct: Structure):
    return [
        (
            str(struct.uni_chain_id[i]),
            int(struct.atom_array.res_id[i]),
            str(struct.atom_array.res_name[i]),
            str(struct.atom_array.atom_name[i]),
        )
        for i in range(len(struct.atom_array))
    ]


def summarize_structure_diff(
    ref_cif: Path | str,
    model_cif: Path | str,
    chain_map_csv: Path | str,
    pdb: str,
    chain: str,
    model: str,
    config_variant: str = "",
) -> dict:
    lookup = ChainMapLookup(chain_map_csv)
    row = lookup.find(pdb=pdb, chain=chain, model=model, config_variant=config_variant)
    if row is None:
        raise ValueError(
            f"No chain_map row found for pdb={pdb}, chain={chain}, model={model}, config_variant={config_variant}"
        )

    ref_struct = _load_clean_structure(ref_cif, is_ref=True)
    model_struct = _load_clean_structure(model_cif, is_ref=False)

    ref_atom_keys = _atom_keys(ref_struct)
    model_atom_keys = _atom_keys(model_struct)
    ref_res_keys = _residue_keys(ref_struct)
    model_res_keys = _residue_keys(model_struct)

    ref_chain_ids = np.unique(ref_struct.uni_chain_id).tolist()
    model_chain_ids = np.unique(model_struct.uni_chain_id).tolist()

    ref_atom_key_set = set(ref_atom_keys)
    model_atom_key_set = set(model_atom_keys)
    common_atom_keys = ref_atom_key_set & model_atom_key_set

    ref_res_key_set = set(ref_res_keys)
    model_res_key_set = set(model_res_keys)
    common_res_keys = ref_res_key_set & model_res_key_set

    return {
        "pdb": pdb,
        "chain": chain,
        "model": model,
        "config_variant": config_variant,
        "chain_map_row": {
            "peptide_chains": row.peptide_chains,
            "receptor_chains": row.receptor_chains,
            "ligand_chains": row.ligand_chains,
            "all_chains": row.all_chains,
        },
        "ref": {
            "n_atoms": len(ref_struct.atom_array),
            "n_residue_keys": len(ref_res_key_set),
            "n_atom_keys": len(ref_atom_key_set),
            "chains": ref_chain_ids,
        },
        "model": {
            "n_atoms": len(model_struct.atom_array),
            "n_residue_keys": len(model_res_key_set),
            "n_atom_keys": len(model_atom_key_set),
            "chains": model_chain_ids,
        },
        "overlap": {
            "common_atoms": len(common_atom_keys),
            "common_residues": len(common_res_keys),
            "ref_only_atoms": len(ref_atom_key_set - model_atom_key_set),
            "model_only_atoms": len(model_atom_key_set - ref_atom_key_set),
            "ref_only_residues": len(ref_res_key_set - model_res_key_set),
            "model_only_residues": len(model_res_key_set - ref_res_key_set),
        },
    }