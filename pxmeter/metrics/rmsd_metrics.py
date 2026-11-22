#
# Modified 2026 — generalized RMSDMetrics to support peptides as a
# single multi-chain entity: added peptide_chain_ids / receptor_chain_ids constructor args,
# added _find_peptide_and_pocket for backbone-based pocket selection, and extended
# calc_pocket_aligned_rmsd to accept a ChainMapRow.

from __future__ import annotations

from typing import Optional, Union

import numpy as np
from scipy.spatial import KDTree

from pxmeter.chain_map import ChainMapRow
from pxmeter.constants import POLYMER
from pxmeter.data.struct import Structure
from pxmeter.metrics.rmsd import partially_aligned_rmsd


class RMSDMetrics:
    """
    Calculating RMSD metrics between a reference structure and a model structure.

    Backward-compatible behavior:
    - If ref_lig_label_asym_id is provided, PXMeter behaves like the original code.
    - If peptide_chain_ids is provided, PXMeter treats the peptide as one entity
      spanning multiple chains and computes a single pocket-aligned RMSD.
    """

    def __init__(
        self,
        ref_struct: Structure,
        model_struct: Structure,
        ref_lig_label_asym_id: Optional[Union[str, list[str]]] = None,
        peptide_chain_ids: Optional[list[str]] = None,
        receptor_chain_ids: Optional[list[str]] = None,
    ):
        self.ref_struct = ref_struct
        self.model_struct = model_struct
        self.ref_lig_label_asym_id = ref_lig_label_asym_id
        self.peptide_chain_ids = peptide_chain_ids or []
        self.receptor_chain_ids = receptor_chain_ids or []

    @staticmethod
    def _find_ligand_and_pocket_by_lig_id(
        struct: Structure,
        lig_label_asym_id: Union[str, list[str]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Original PXMeter logic:
        - ligand is defined by chain ID(s)
        - pocket is the dominant polymer backbone chain within 10 Å
        """
        is_polymer = struct.get_mask_for_given_entity_types(POLYMER)

        if isinstance(lig_label_asym_id, str):
            lig_label_asym_ids = [lig_label_asym_id]
        else:
            lig_label_asym_ids = list(lig_label_asym_id)

        polymer_backbone = (
            is_polymer & np.isin(struct.atom_array.atom_name, ["CA", "C1'"])
        ).astype(bool)

        kdtree = KDTree(struct.atom_array.coord)

        ligand_mask_list = []
        pocket_mask_list = []
        for lig_label_asym_id in lig_label_asym_ids:
            assert np.isin(
                lig_label_asym_id, struct.uni_chain_id
            ), f"{lig_label_asym_id} is not in the label_asym_id of the AtomArray."

            ligand_mask = struct.uni_chain_id == lig_label_asym_id
            lig_pos = struct.atom_array.coord[ligand_mask]

            near_atom_indices = np.unique(
                np.concatenate(kdtree.query_ball_point(lig_pos, r=10.0))
            )
            near_atoms = np.array(
                [True if i in near_atom_indices else False for i in range(len(struct.atom_array))],
                dtype=bool,
            )

            primary_chain_candidates = near_atoms & polymer_backbone
            primary_chain_candidates_uni_chain_id = struct.uni_chain_id[
                primary_chain_candidates
            ]

            max_atom = 0
            primary_chain_id = None
            for chain_id in np.unique(primary_chain_candidates_uni_chain_id):
                n_atoms = np.sum(primary_chain_candidates_uni_chain_id == chain_id)
                if n_atoms > max_atom:
                    max_atom = n_atoms
                    primary_chain_id = chain_id

            assert primary_chain_id is not None, (
                f"No primary chain found for ligand ({lig_label_asym_id=})."
            )

            pocket_mask = primary_chain_candidates & (
                struct.uni_chain_id == primary_chain_id
            )

            num_pocket_atoms = np.sum(pocket_mask)
            num_ligand_atoms = np.sum(ligand_mask)
            assert num_ligand_atoms >= 1, (
                f"No ligand atoms found. (lig chain: {lig_label_asym_id})"
            )
            assert num_pocket_atoms >= 3, (
                "Pocket not found or less than 3 backbone atoms "
                f"(lig chain: {lig_label_asym_id}, found {num_pocket_atoms} "
                f"backbone atoms of pocket chain {primary_chain_id})."
            )

            ligand_mask_list.append(ligand_mask)
            pocket_mask_list.append(pocket_mask)

        ligand_mask_by_pockets = np.array(ligand_mask_list).astype(bool)
        pocket_mask_by_pockets = np.array(pocket_mask_list).astype(bool)
        return ligand_mask_by_pockets, pocket_mask_by_pockets

    @staticmethod
    def _find_peptide_and_pocket(
        struct: Structure,
        peptide_chain_ids: list[str],
        receptor_chain_ids: Optional[list[str]] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Peptide-aware logic:
        - peptide is all atoms in peptide_chain_ids
        - pocket is chosen from nearby polymer backbone atoms within 10 Å
        - receptor_chain_ids can optionally restrict the pocket search
        """
        peptide_chain_ids = [str(x) for x in peptide_chain_ids]
        receptor_chain_ids = [str(x) for x in (receptor_chain_ids or [])]

        if not peptide_chain_ids:
            raise ValueError("peptide_chain_ids must be provided for peptide RMSD.")

        is_polymer = struct.get_mask_for_given_entity_types(POLYMER)
        polymer_backbone = (
            is_polymer & np.isin(struct.atom_array.atom_name, ["CA", "C1'"])
        ).astype(bool)

        peptide_mask = np.isin(struct.uni_chain_id, peptide_chain_ids)
        assert np.any(peptide_mask), (
            f"None of the peptide chains were found in the structure: {peptide_chain_ids}"
        )

        kdtree = KDTree(struct.atom_array.coord)
        lig_pos = struct.atom_array.coord[peptide_mask]

        near_atom_indices = np.unique(np.concatenate(kdtree.query_ball_point(lig_pos, r=10.0)))
        near_atoms = np.array(
            [True if i in near_atom_indices else False for i in range(len(struct.atom_array))],
            dtype=bool,
        )

        pocket_candidates = near_atoms & polymer_backbone
        if receptor_chain_ids:
            pocket_candidates = pocket_candidates & np.isin(
                struct.uni_chain_id, receptor_chain_ids
            )

        # If receptor restriction removes everything, fall back to the original behavior.
        if not np.any(pocket_candidates):
            pocket_candidates = near_atoms & polymer_backbone

        pocket_candidates_uni_chain_id = struct.uni_chain_id[pocket_candidates]

        max_atom = 0
        primary_chain_id = None
        for chain_id in np.unique(pocket_candidates_uni_chain_id):
            n_atoms = np.sum(pocket_candidates_uni_chain_id == chain_id)
            if n_atoms > max_atom:
                max_atom = n_atoms
                primary_chain_id = chain_id

        assert primary_chain_id is not None, "No pocket chain found for peptide RMSD."

        pocket_mask = pocket_candidates & (struct.uni_chain_id == primary_chain_id)

        num_pocket_atoms = np.sum(pocket_mask)
        num_peptide_atoms = np.sum(peptide_mask)
        assert num_peptide_atoms >= 1, "No peptide atoms found."
        assert num_pocket_atoms >= 3, (
            "Pocket not found or less than 3 backbone atoms "
            f"(peptide chains: {peptide_chain_ids}, found {num_pocket_atoms} "
            f"backbone atoms of pocket chain {primary_chain_id})."
        )

        return peptide_mask, pocket_mask

    def calc_pocket_aligned_rmsd(
        self,
        chain_map_row: Optional[ChainMapRow] = None,
    ):
        """
        Calculate RMSD between model and reference structure after pocket alignment.

        If chain_map_row is supplied, peptide_chain_ids/receptor_chain_ids are used.
        Otherwise falls back to the original ligand-chain behavior.
        """
        if chain_map_row is not None and chain_map_row.peptide_chains:
            ligand_mask_by_pockets, pocket_mask_by_pockets = self._find_peptide_and_pocket(
                self.ref_struct,
                peptide_chain_ids=chain_map_row.peptide_chains,
                receptor_chain_ids=chain_map_row.receptor_chains,
            )
        else:
            if self.ref_lig_label_asym_id is None:
                raise ValueError(
                    "Either ref_lig_label_asym_id or chain_map_row must be provided."
                )
            ligand_mask_by_pockets, pocket_mask_by_pockets = self._find_ligand_and_pocket_by_lig_id(
                self.ref_struct,
                lig_label_asym_id=self.ref_lig_label_asym_id,
            )

        rmsd_result_dict = {}
        for pocket_mask, ligand_mask in zip(
            pocket_mask_by_pockets, ligand_mask_by_pockets
        ):
            ref_lig_chain_id = self.ref_struct.uni_chain_id[ligand_mask][0]
            ref_pocket_chain_id = self.ref_struct.uni_chain_id[pocket_mask][0]

            pocket_rmsd, lig_rmsd, _, _ = partially_aligned_rmsd(
                self.model_struct.atom_array.coord,
                self.ref_struct.atom_array.coord,
                align_mask=pocket_mask,
                rmsd_mask=ligand_mask,
                reduce=True,
                allow_reflection=False,
                src_valid_mask=self.model_struct.valid_mask,
                tar_valid_mask=self.ref_struct.valid_mask,
            )
            rmsd_result_dict[ref_lig_chain_id] = {
                "ref_pocket_chain": ref_pocket_chain_id,
                "lig_rmsd": lig_rmsd,
                "pocket_rmsd": pocket_rmsd,
            }
        return rmsd_result_dict