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

"""
Pocket-aligned peptide RMSD.

1. Peptide entity = every chain listed in the peptide + ligand columns of the
   chain map, per side. The map is exhaustive, so nothing is inferred here.
2. Pocket = reference receptor backbone atoms (CA / C1') within `pocket_radius`
   of the reference peptide.
3. Superpose the model receptor onto the reference on those pocket atoms.
4. Peptide RMSD under that transform (`lig_rmsd`).

Optionally also CAPRI interface RMSD (`irmsd`, and a CA / C1'-only `irmsd_ca`;
see `calc_irmsd`), which shares
every correspondence step above but fits on the atoms it scores -- the
interface backbone of both sides -- instead of inheriting the pocket
transform. The two answer different questions: `lig_rmsd` is peptide
placement, `irmsd` is interface shape, and because the receptor supplies most
of the interface atoms, `irmsd` dilutes peptide error heavily.

The two entities are matched as graphs: nodes are residues labelled by residue
name, edges are covalent bonds. Residue and bond counts must agree first, so a
mismatch is reported rather than worked around.

Terminal caps (NH2, NHE) are excluded from both entities. They are blocking
groups rather than residues -- a single nitrogen, no backbone -- and
predictors emit them as separate residues while depositions often fold them
into the terminus or leave them out, so counting them makes two descriptions
of the same molecule disagree.

Atom counts are reported but not enforced: predictors commonly keep leaving
atoms (an OXT on a residue that is amide-bonded onward), which have no
counterpart in the reference and are dropped per residue.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial import KDTree

from pxmeter.chain_map import ChainMapLookup
from pxmeter.constants import POLYMER
from pxmeter.data.struct import Structure
from pxmeter.metrics.dockq import DOCKQ_BACKBONE_ATOMS, INTERFACE_THRESHOLD
from pxmeter.metrics.rmsd import align_src_to_tar, apply_transform, rmsd as compute_rmsd


BACKBONE_ATOM_NAMES = ("CA", "C1'")
CAP_RES_NAMES = ("NH2", "NHE")
MAX_ISOMORPHISMS = 64


@dataclass(frozen=True)
class ResKey:
    chain: str
    res_id: int
    res_name: str


# --------------------------------------------------------------------------- #
# Chains
# --------------------------------------------------------------------------- #


def _chain_id_arrays(struct: Structure) -> list[tuple[str, np.ndarray]]:
    """Label IDs first: the chain map is written in label_asym_id."""
    aa = struct.atom_array
    out: list[tuple[str, np.ndarray]] = [
        ("uni_chain_id", np.asarray(struct.uni_chain_id, dtype=str))
    ]
    for attr in getattr(aa, "get_annotation_categories", lambda: [])():
        if attr in ("auth_asym_id", "auth_chain_id"):
            out.append((attr, np.asarray(getattr(aa, attr), dtype=str)))
    out.append(("chain_id", np.asarray(aa.chain_id, dtype=str)))
    return out


def resolve_chains(
    struct: Structure, required: list[str], role: str, space: str = "auto"
) -> tuple[np.ndarray, str]:
    """
    Chain-ID array containing every chain the map names for this side.

    `space` is "label", "auth" or "auto". Pinning matters: label and author
    IDs collide across chains, so a map written in one space can select a
    different molecule in the other. In 25II label chain C is the peptide
    while author chain C is the 174-residue receptor, and both maps also
    contain the receptor chain A, so "auto" would pick author and score the
    wrong entity.
    """
    need = {str(x) for x in required if str(x)}
    if not need:
        raise ValueError(f"empty_chain_map: no {role} chains listed")

    arrays = _chain_id_arrays(struct)
    if space == "label":
        arrays = [a for a in arrays if a[0] == "uni_chain_id"]
    elif space == "auth":
        arrays = [a for a in arrays if a[0] != "uni_chain_id"]

    tried: dict[str, list[str]] = {}
    for name, arr in arrays:
        present = set(arr.tolist())
        if need <= present:
            return arr, name
        tried[name] = sorted(present)

    raise ValueError(
        f"chains_not_found: {role} chains {sorted(need)} absent from every chain-ID source "
        f"(space={space}).\n" + "\n".join(f"  {k}: {v}" for k, v in tried.items())
    )


def describe_chain(struct: Structure, chain_arr: np.ndarray, chain: str) -> list[tuple[int, str]]:
    aa = struct.atom_array
    idx = np.where(chain_arr == str(chain))[0]
    res_ids = aa.res_id[idx]
    return [
        (int(r), str(aa.res_name[idx[res_ids == r][0]]))
        for r in sorted({int(x) for x in res_ids})
    ]


# --------------------------------------------------------------------------- #
# Entity
# --------------------------------------------------------------------------- #


def entity(
    struct: Structure, chains: list[str], chain_arr: np.ndarray
) -> tuple[list[ResKey], dict[ResKey, dict[str, int]], nx.Graph, list[str]]:
    """
    Residues, their atom-name lookups, the covalent residue graph, and the
    terminal caps that were excluded.
    """
    aa = struct.atom_array
    label_arr = np.asarray(struct.uni_chain_id, dtype=str)
    polymer_mask = struct.get_mask_for_given_entity_types(POLYMER)
    wanted = {str(c) for c in chains if str(c)}

    idx = np.where(np.isin(chain_arr, sorted(wanted)))[0]
    if len(idx) == 0:
        raise ValueError(f"empty_entity: chains {sorted(wanted)} select no atoms")

    # Terminal caps are blocking groups, not residues. Bonds through them are
    # skipped too, since their atoms never enter `by_atom`.
    cap_mask = np.isin(aa.res_name[idx], CAP_RES_NAMES)
    caps = sorted({
        f"{aa.res_name[a]}({label_arr[a]}/{aa.res_id[a]})" for a in idx[cap_mask]
    })
    idx = idx[~cap_mask]
    if len(idx) == 0:
        raise ValueError(f"empty_entity: chains {sorted(wanted)} contain only caps")

    # Key on (chain, label chain, res_id): one author chain can hold several
    # entity instances that reuse residue numbering.
    residues: list[ResKey] = []
    atoms: dict[ResKey, dict[str, int]] = {}
    by_atom: dict[int, ResKey] = {}
    is_polymer: dict[ResKey, bool] = {}
    label_of: dict[ResKey, str] = {}
    seen: dict[tuple[str, str, int], ResKey] = {}

    for a in idx[np.lexsort((aa.res_id[idx], label_arr[idx], chain_arr[idx]))]:
        a = int(a)
        gk = (str(chain_arr[a]), str(label_arr[a]), int(aa.res_id[a]))
        key = seen.get(gk)
        if key is None:
            key = ResKey(str(chain_arr[a]), int(aa.res_id[a]), str(aa.res_name[a]))
            seen[gk] = key
            residues.append(key)
            atoms[key] = {}
            is_polymer[key] = bool(polymer_mask[a])
            label_of[key] = str(label_arr[a])
        atoms[key].setdefault(str(aa.atom_name[a]), a)
        by_atom[a] = key

    graph = nx.Graph()
    for r in residues:
        graph.add_node(r, res_name=r.res_name)

    bonds = getattr(aa, "bonds", None)
    if bonds is not None:
        try:
            arr = bonds.as_array()
        except Exception:
            arr = None
        if arr is not None:
            for i, j in zip(arr[:, 0], arr[:, 1]):
                ri, rj = by_atom.get(int(i)), by_atom.get(int(j))
                if ri is not None and rj is not None and ri != rj:
                    graph.add_edge(ri, rj)

    # Consecutive residues of a polymer chain are bonded by construction.
    # A removed cap can leave a numbering gap, so allow a step of more than
    # one when no residue sits between the two.
    by_label: dict[str, list[ResKey]] = {}
    for r in residues:
        if is_polymer[r]:
            by_label.setdefault(label_of[r], []).append(r)
    for group in by_label.values():
        ordered = sorted(group, key=lambda r: r.res_id)
        for a, b in zip(ordered, ordered[1:]):
            if b.res_id - a.res_id == 1:
                graph.add_edge(a, b)

    return residues, atoms, graph, caps


def _topology(graph: nx.Graph) -> dict:
    n, m = graph.number_of_nodes(), graph.number_of_edges()
    comps = nx.number_connected_components(graph)
    return {
        "n_residues": n,
        "n_bonds": m,
        "n_components": comps,
        "cyclomatic_number": m - n + comps,
    }


# --------------------------------------------------------------------------- #
# Correspondence
# --------------------------------------------------------------------------- #


def residue_maps(
    ref_graph: nx.Graph, model_graph: nx.Graph
) -> tuple[list[list[tuple[ResKey, ResKey]]], str]:
    """
    Labelled correspondences reference -> model, and the mode used.

    Isomorphism first. Failing that, the sparser graph is embedded into the
    denser one as a monomorphism: predictors routinely omit the bond record
    that closes a macrocycle, so the model is the same molecule minus an edge.
    Every bond a side does record must still be present in the other.

    Several results mean the molecule is symmetric.
    """
    def node_match(a, b):
        return a.get("res_name") == b.get("res_name")

    matcher = nx.algorithms.isomorphism.GraphMatcher(
        ref_graph, model_graph, node_match=node_match)
    out = []
    for m in matcher.isomorphisms_iter():
        out.append(sorted(m.items(), key=lambda kv: (kv[0].chain, kv[0].res_id)))
        if len(out) >= MAX_ISOMORPHISMS:
            break
    if out:
        return out, "isomorphism"

    flip = model_graph.number_of_edges() > ref_graph.number_of_edges()
    dense, sparse = (model_graph, ref_graph) if flip else (ref_graph, model_graph)
    matcher = nx.algorithms.isomorphism.GraphMatcher(dense, sparse, node_match=node_match)
    for m in matcher.subgraph_monomorphisms_iter():
        pairs = [(v, k) for k, v in m.items()] if flip else list(m.items())
        out.append(sorted(pairs, key=lambda kv: (kv[0].chain, kv[0].res_id)))
        if len(out) >= MAX_ISOMORPHISMS:
            break
    return out, "monomorphism"


def pair_atoms(
    res_pairs: list[tuple[ResKey, ResKey]],
    ref_atoms: dict[ResKey, dict[str, int]],
    model_atoms: dict[ResKey, dict[str, int]],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Atoms paired by name inside each matched residue; unmatched atoms reported."""
    ref_idx: list[int] = []
    model_idx: list[int] = []
    dropped: list[str] = []

    for ref_key, model_key in res_pairs:
        r_names, m_names = ref_atoms[ref_key], model_atoms[model_key]
        for nm in sorted(set(r_names) & set(m_names)):
            ref_idx.append(r_names[nm])
            model_idx.append(m_names[nm])
        for nm in sorted(set(r_names) - set(m_names)):
            dropped.append(f"ref_only {ref_key.res_name}/{ref_key.res_id}/{nm}")
        for nm in sorted(set(m_names) - set(r_names)):
            dropped.append(f"model_only {model_key.res_name}/{model_key.res_id}/{nm}")

    if not ref_idx:
        raise ValueError("no_atom_pairs: no peptide atoms could be paired")
    return np.array(ref_idx, dtype=int), np.array(model_idx, dtype=int), dropped


# --------------------------------------------------------------------------- #
# Pocket
# --------------------------------------------------------------------------- #


def ref_pocket_mask(
    struct: Structure,
    peptide_atom_idx: np.ndarray,
    receptor_chains: list[str],
    chain_arr: np.ndarray,
    radius: float,
) -> np.ndarray:
    aa = struct.atom_array
    peptide_mask = np.zeros(len(aa), dtype=bool)
    peptide_mask[peptide_atom_idx] = True

    receptor_mask = np.isin(chain_arr, receptor_chains) & ~peptide_mask
    if not receptor_mask.any():
        raise ValueError(f"no_receptor: no reference receptor atoms in {receptor_chains}")

    is_polymer = struct.get_mask_for_given_entity_types(POLYMER)
    backbone = is_polymer & np.isin(aa.atom_name, BACKBONE_ATOM_NAMES)

    neighbours = KDTree(aa.coord).query_ball_point(aa.coord[peptide_mask], r=radius)
    flat = [i for sub in neighbours for i in sub]
    near = np.zeros(len(aa), dtype=bool)
    if flat:
        near[np.unique(np.asarray(flat, dtype=int))] = True

    mask = near & backbone & receptor_mask
    if not mask.any():
        raise ValueError(f"empty_pocket: no receptor backbone within {radius} A of the peptide")
    return mask


def _chain_residues(struct: Structure, chain: str, arr: np.ndarray) -> tuple[list[int], list[str]]:
    aa = struct.atom_array
    idx = np.where(arr == str(chain))[0]
    if len(idx) == 0:
        return [], []
    res_ids = aa.res_id[idx]
    uniq = sorted({int(r) for r in res_ids})
    return uniq, [str(aa.res_name[idx[res_ids == r][0]]) for r in uniq]


def receptor_residue_map(
    ref_struct: Structure,
    model_struct: Structure,
    ref_chain: str,
    model_chain: str,
    ref_arr: np.ndarray,
    model_arr: np.ndarray,
) -> tuple[dict[int, int], str]:
    """Reference residue id -> model residue id; res_id identity, else sequence alignment."""
    ref_ids, ref_names = _chain_residues(ref_struct, ref_chain, ref_arr)
    model_ids, model_names = _chain_residues(model_struct, model_chain, model_arr)
    if not ref_ids or not model_ids:
        return {}, "empty"

    model_by_id = dict(zip(model_ids, model_names))
    direct = {rid: rid for rid, nm in zip(ref_ids, ref_names) if model_by_id.get(rid) == nm}
    if len(direct) / len(ref_ids) >= 0.9:
        return direct, "res_id"

    aligned: dict[int, int] = {}
    for a, b, size in SequenceMatcher(None, ref_names, model_names,
                                      autojunk=False).get_matching_blocks():
        for k in range(size):
            aligned[ref_ids[a + k]] = model_ids[b + k]
    return (aligned, "sequence") if len(aligned) > len(direct) else (direct, "res_id")


def pocket_atom_pairs(
    ref_struct: Structure,
    model_struct: Structure,
    ref_pocket_idx: np.ndarray,
    ref_receptor_chains: list[str],
    model_receptor_chains: list[str],
    ref_arr: np.ndarray,
    model_arr: np.ndarray,
    atom_names: tuple[str, ...] = BACKBONE_ATOM_NAMES,
) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    if len(ref_receptor_chains) != len(model_receptor_chains):
        raise ValueError(
            "receptor_chain_count: differs between reference and model: "
            f"{ref_receptor_chains} vs {model_receptor_chains}"
        )

    ref_aa, model_aa = ref_struct.atom_array, model_struct.atom_array
    is_polymer = model_struct.get_mask_for_given_entity_types(POLYMER)
    model_backbone = is_polymer & np.isin(model_aa.atom_name, list(atom_names))

    ref_out: list[int] = []
    model_out: list[int] = []
    methods: dict[str, str] = {}

    for ref_chain, model_chain in zip(ref_receptor_chains, model_receptor_chains):
        ref_sel = ref_pocket_idx[ref_arr[ref_pocket_idx] == str(ref_chain)]
        model_sel = np.where(model_backbone & (model_arr == str(model_chain)))[0]
        if len(ref_sel) == 0 or len(model_sel) == 0:
            continue

        mapping, how = receptor_residue_map(
            ref_struct, model_struct, ref_chain, model_chain, ref_arr, model_arr
        )
        methods[f"{ref_chain}->{model_chain}"] = how
        if not mapping:
            continue

        lookup: dict[tuple[int, str], int] = {}
        for a in model_sel:
            lookup.setdefault((int(model_aa.res_id[a]), str(model_aa.atom_name[a])), int(a))

        for a in ref_sel:
            mid = mapping.get(int(ref_aa.res_id[a]))
            if mid is None:
                continue
            m = lookup.get((mid, str(ref_aa.atom_name[a])))
            if m is not None:
                ref_out.append(int(a))
                model_out.append(m)

    if not ref_out:
        raise ValueError("no_pocket_pairs: no pocket atoms matched between reference and model")
    return np.array(ref_out, dtype=int), np.array(model_out, dtype=int), methods


# --------------------------------------------------------------------------- #
# Interface (CAPRI iRMSD)
# --------------------------------------------------------------------------- #


def interface_residues(
    struct: Structure,
    peptide_atom_idx: np.ndarray,
    receptor_chains: list[str],
    chain_arr: np.ndarray,
    radius: float = INTERFACE_THRESHOLD,
) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
    """
    CAPRI interface, read off the reference: residues with any heavy-atom
    contact within `radius`, on both sides.

    Membership is decided by every heavy atom, sidechains included, and is
    all-or-nothing per residue -- only the backbone of a recruited residue is
    scored later, so a residue reaching in by its sidechain still contributes
    its full backbone. That makes this set a superset of the CA-only pocket
    from `ref_pocket_mask`, where a residue is kept only if its CA is itself
    within the radius.

    Keys are (chain, res_id) in reference space, which is unique because the
    reference is pinned to label chain IDs.

    Returns:
        receptor interface residues, peptide interface residues
    """
    aa = struct.atom_array
    peptide_mask = np.zeros(len(aa), dtype=bool)
    peptide_mask[peptide_atom_idx] = True

    receptor_mask = np.isin(chain_arr, receptor_chains) & ~peptide_mask
    if not receptor_mask.any():
        raise ValueError(f"no_receptor: no reference receptor atoms in {receptor_chains}")

    rec_idx = np.where(receptor_mask)[0]
    pep_idx = np.asarray(peptide_atom_idx, dtype=int)
    hits = KDTree(aa.coord[rec_idx]).query_ball_point(aa.coord[pep_idx], r=radius)

    rec_res: set[tuple[str, int]] = set()
    pep_res: set[tuple[str, int]] = set()
    for p_atom, neighbours in zip(pep_idx, hits):
        if not neighbours:
            continue
        pep_res.add((str(chain_arr[p_atom]), int(aa.res_id[p_atom])))
        for n in neighbours:
            a = int(rec_idx[n])
            rec_res.add((str(chain_arr[a]), int(aa.res_id[a])))
    return rec_res, pep_res


def calc_irmsd(
    ref_struct: Structure,
    model_struct: Structure,
    ref_peptide_atoms: np.ndarray,
    res_pairs: list[tuple[ResKey, ResKey]],
    ref_atoms: dict[ResKey, dict[str, int]],
    model_atoms: dict[ResKey, dict[str, int]],
    ref_receptor_chains: list[str],
    model_receptor_chains: list[str],
    ref_arr: np.ndarray,
    model_arr: np.ndarray,
    radius: float = INTERFACE_THRESHOLD,
    atom_names: tuple[str, ...] = DOCKQ_BACKBONE_ATOMS,
    suffix: str = "",
) -> dict:
    """
    CAPRI interface RMSD: fit on the interface backbone of both sides, score
    the same atoms.

    `atom_names` picks the backbone atoms fitted and scored. The default is
    the DockQ set; `BACKBONE_ATOM_NAMES` (CA / C1') gives the CA-only
    variant. The interface residues are the same either way -- only the atoms
    taken from each recruited residue change. `suffix` goes on the result keys
    (`irmsd{suffix}` etc.) so both variants can sit in one row.

    Deliberately does NOT reuse the pocket transform -- fitting on the scored
    atoms is what separates this from `lig_rmsd`. Everything upstream of the
    geometry is shared: the same chain resolution, the same graph-matched
    peptide correspondence in `res_pairs`, the same receptor residue mapping.

    `res_pairs` is the correspondence already chosen for `lig_rmsd` rather
    than one re-minimised for this metric, so both columns of a row describe
    the same atom pairing.

    Returns a dict whose `irmsd` is None, with a `irmsd_status` reason, when
    the interface is degenerate. Never 0.0: that is a perfect score, and an
    empty atom set is the opposite of evidence for one.
    """
    aa = ref_struct.atom_array
    rec_res, pep_res = interface_residues(
        ref_struct,
        ref_peptide_atoms,
        [str(c) for c in ref_receptor_chains if str(c)],
        ref_arr,
        radius,
    )

    k_irmsd, k_status = f"irmsd{suffix}", f"irmsd{suffix}_status"
    k_n, k_n_rec, k_n_pep = (
        f"n_interface_atoms{suffix}",
        f"n_interface_atoms_receptor{suffix}",
        f"n_interface_atoms_peptide{suffix}",
    )
    out = {
        k_irmsd: None,
        k_status: "ok",
        "n_interface_residues_receptor": len(rec_res),
        "n_interface_residues_peptide": len(pep_res),
        k_n: 0,
        k_n_rec: 0,
        k_n_pep: 0,
    }

    # Receptor half: the full backbone of every recruited residue, whether or
    # not those particular atoms fall inside the radius.
    is_polymer = ref_struct.get_mask_for_given_entity_types(POLYMER)
    backbone = is_polymer & np.isin(aa.atom_name, list(atom_names))
    want = np.zeros(len(aa), dtype=bool)
    for a in np.where(backbone)[0]:
        if (str(ref_arr[a]), int(aa.res_id[a])) in rec_res:
            want[a] = True

    if not want.any():
        out[k_status] = "no_receptor_backbone"
        return out

    try:
        rec_ref_idx, rec_model_idx, _ = pocket_atom_pairs(
            ref_struct,
            model_struct,
            np.where(want)[0],
            ref_receptor_chains,
            model_receptor_chains,
            ref_arr,
            model_arr,
            atom_names=atom_names,
        )
    except ValueError as exc:
        out[k_status] = str(exc).split(":")[0]
        return out

    # Peptide half: backbone of interface residues, from the chosen correspondence.
    pep_ref_idx: list[int] = []
    pep_model_idx: list[int] = []
    for ref_key, model_key in res_pairs:
        if (ref_key.chain, ref_key.res_id) not in pep_res:
            continue
        r_names, m_names = ref_atoms[ref_key], model_atoms[model_key]
        for nm in atom_names:
            if nm in r_names and nm in m_names:
                pep_ref_idx.append(r_names[nm])
                pep_model_idx.append(m_names[nm])

    if not pep_ref_idx:
        # Reachable for a macrocycle built with no standard backbone naming;
        # scoring the receptor alone would not be an interface RMSD.
        out[k_status] = "no_peptide_backbone"
        out[k_n_rec] = int(len(rec_ref_idx))
        return out

    ref_xyz = np.concatenate([aa.coord[rec_ref_idx], aa.coord[np.array(pep_ref_idx, dtype=int)]])
    model_xyz = np.concatenate(
        [
            model_struct.atom_array.coord[rec_model_idx],
            model_struct.atom_array.coord[np.array(pep_model_idx, dtype=int)],
        ]
    )

    rot, trans = align_src_to_tar(
        model_xyz,
        ref_xyz,
        atom_mask=np.ones(len(ref_xyz), dtype=bool),
        allow_reflection=False,
    )
    out[k_irmsd] = float(
        compute_rmsd(apply_transform(model_xyz, rot, trans), ref_xyz, reduce=True)
    )
    out[k_n] = int(len(ref_xyz))
    out[k_n_rec] = int(len(rec_ref_idx))
    out[k_n_pep] = int(len(pep_ref_idx))
    return out


# --------------------------------------------------------------------------- #
# Debug output
# --------------------------------------------------------------------------- #


def _dump(path: Path, rows: list[list], header: list[str], delimiter: str = ",") -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f, delimiter=delimiter)
        w.writerow(header)
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def calc_peptide_pocket_rmsd(
    ref_struct: Structure,
    model_struct: Structure,
    chain_map_csv: Path | str,
    pdb: str,
    chain: str,
    model: str,
    config_variant: str = "",
    pocket_radius: float = 10.0,
    model_chain_space: str = "auto",
    debug_dir: Path | str | None = "./pxmeter_debug",
    compute_irmsd: bool = True,
    interface_radius: float = INTERFACE_THRESHOLD,
) -> dict:
    lookup = ChainMapLookup(chain_map_csv)
    row = lookup.find(pdb=pdb, chain=chain, model=model, config_variant=config_variant)
    if row is None:
        raise ValueError(
            f"no_chain_map_row: pdb={pdb} chain={chain} model={model} "
            f"config_variant={config_variant}"
        )

    ref_pep = sorted({str(c) for c in row.ref_peptide_chains + row.ref_ligand_chains if str(c)})
    ref_rec = sorted({str(c) for c in row.ref_receptor_chains if str(c)})
    model_pep = sorted({str(c) for c in row.model_peptide_chains + row.model_ligand_chains if str(c)})
    model_rec = sorted({str(c) for c in row.model_receptor_chains if str(c)})

    ref_arr, ref_src = resolve_chains(ref_struct, ref_pep + ref_rec, "reference", "label")
    model_arr, model_src = resolve_chains(
        model_struct, model_pep + model_rec, "model", model_chain_space)

    ref_res, ref_atoms, ref_graph, ref_caps = entity(ref_struct, ref_pep, ref_arr)
    model_res, model_atoms, model_graph, model_caps = entity(model_struct, model_pep, model_arr)

    for side, caps in (("reference", ref_caps), ("model", model_caps)):
        if caps:
            print(f"  NOTE: excluded {side} terminal caps: {', '.join(caps)}")

    ref_top, model_top = _topology(ref_graph), _topology(model_graph)
    if ref_top["n_residues"] - model_top["n_residues"] > 1:
        raise ValueError(
            f"residue_count: ref={ref_top['n_residues']} model={model_top['n_residues']}\n"
            f"  ref:   {[r.res_name for r in ref_res]}\n"
            f"  model: {[r.res_name for r in model_res]}"
        )
    n_bond_diff = model_top["n_bonds"] - ref_top["n_bonds"]
    if n_bond_diff:
        print(
            f"  NOTE: bond records differ by {n_bond_diff:+d} "
            f"(ref {ref_top['n_bonds']}, model {model_top['n_bonds']}); "
            "usually an unrecorded macrocyclization"
        )

    candidates, match_mode = residue_maps(ref_graph, model_graph)
    if not candidates:
        raise ValueError(
            "no_correspondence: residue counts agree but no labelled mapping preserves "
            "the recorded bonds.\n"
            f"  ref:   {ref_top}  {[r.res_name for r in ref_res]}\n"
            f"  model: {model_top}  {[r.res_name for r in model_res]}"
        )

    ref_peptide_atoms = np.array([a for r in ref_res for a in ref_atoms[r].values()], dtype=int)
    n_model_atoms = sum(len(model_atoms[r]) for r in model_res)

    pocket_mask = ref_pocket_mask(
        ref_struct, ref_peptide_atoms, ref_rec, ref_arr, pocket_radius)
    n_ref_pocket = int(pocket_mask.sum())

    ref_pocket_idx, model_pocket_idx, match_methods = pocket_atom_pairs(
        ref_struct, model_struct, np.where(pocket_mask)[0],
        row.ref_receptor_chains, row.model_receptor_chains, ref_arr, model_arr,
    )

    ref_pocket_xyz = ref_struct.atom_array.coord[ref_pocket_idx]
    model_pocket_xyz = model_struct.atom_array.coord[model_pocket_idx]
    rot, trans = align_src_to_tar(
        model_pocket_xyz, ref_pocket_xyz,
        atom_mask=np.ones(len(ref_pocket_xyz), dtype=bool),
        allow_reflection=False,
    )
    pocket_rmsd = float(
        compute_rmsd(apply_transform(model_pocket_xyz, rot, trans), ref_pocket_xyz, reduce=True)
    )

    pocket_coverage = len(ref_pocket_idx) / n_ref_pocket if n_ref_pocket else 0.0
    if pocket_coverage < 0.5:
        print(
            f"  WARNING: pocket coverage {pocket_coverage:.0%} "
            f"({len(ref_pocket_idx)}/{n_ref_pocket}); alignment may be unreliable"
        )

    # The transform comes only from the receptor, so it is the same for every
    # candidate; taking the best is symmetry correction, not fitting.
    best = None
    for res_pairs in candidates:
        ref_idx, model_idx, dropped = pair_atoms(res_pairs, ref_atoms, model_atoms)
        moved = apply_transform(model_struct.atom_array.coord[model_idx], rot, trans)
        value = float(compute_rmsd(moved, ref_struct.atom_array.coord[ref_idx], reduce=True))
        if best is None or value < best["lig_rmsd"]:
            best = {"lig_rmsd": value, "res_pairs": res_pairs, "ref_idx": ref_idx,
                    "model_idx": model_idx, "moved": moved, "dropped": dropped}

    n_ref_only = sum(1 for d in best["dropped"] if d.startswith("ref_only"))
    n_model_only = len(best["dropped"]) - n_ref_only
    peptide_coverage = len(best["ref_idx"]) / len(ref_peptide_atoms)

    if len(candidates) > 1:
        print(f"  NOTE: {len(candidates)} equivalent correspondences; took the best")
    if n_model_only:
        print(f"  NOTE: {n_model_only} model-only peptide atoms ignored (leaving atoms)")
    if n_ref_only:
        print(
            f"  WARNING: {n_ref_only} reference peptide atoms unmatched; "
            f"{peptide_coverage:.1%} paired"
        )

    # Secondary metric: a failure here must not cost the row its lig_rmsd.
    # Backbone (DockQ atoms) and CA-only (CA / C1') variants on the same interface.
    irmsd_info: dict = {}
    for suffix, atom_names, label in (
        ("", DOCKQ_BACKBONE_ATOMS, "iRMSD"),
        ("_ca", BACKBONE_ATOM_NAMES, "CA iRMSD"),
    ):
        k_irmsd, k_status = f"irmsd{suffix}", f"irmsd{suffix}_status"
        info = {k_irmsd: None, k_status: "not_computed"}
        if compute_irmsd:
            try:
                info = calc_irmsd(
                    ref_struct,
                    model_struct,
                    ref_peptide_atoms,
                    best["res_pairs"],
                    ref_atoms,
                    model_atoms,
                    row.ref_receptor_chains,
                    row.model_receptor_chains,
                    ref_arr,
                    model_arr,
                    radius=interface_radius,
                    atom_names=atom_names,
                    suffix=suffix,
                )
            except Exception as exc:  # noqa: BLE001
                info = {k_irmsd: None, k_status: f"error: {exc}"}
            if info[k_irmsd] is None:
                print(f"  NOTE: {label} not computed ({info[k_status]})")
        irmsd_info.update(info)

    if debug_dir is not None:
        out = Path(debug_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = f"{pdb}_{chain}_{model}" + (f"_{config_variant}" if config_variant else "")
        _dump(
            out / f"{stem}_residue_map.csv",
            [[r.chain, r.res_id, r.res_name, m.chain, m.res_id, m.res_name]
             for r, m in best["res_pairs"]],
            ["ref_chain", "ref_res_id", "ref_res_name",
             "model_chain", "model_res_id", "model_res_name"],
        )
        ref_aa, model_aa = ref_struct.atom_array, model_struct.atom_array
        _dump(
            out / f"{stem}_peptide_pairs.tsv",
            [[i, str(ref_arr[ri]), int(ref_aa.res_id[ri]), str(ref_aa.res_name[ri]),
              str(ref_aa.atom_name[ri]), str(model_arr[mi]), int(model_aa.res_id[mi]),
              round(float(np.linalg.norm(best["moved"][i] - ref_aa.coord[ri])), 3)]
             for i, (ri, mi) in enumerate(zip(best["ref_idx"], best["model_idx"]))],
            ["i", "ref_chain", "ref_res_id", "ref_res_name", "atom_name",
             "model_chain", "model_res_id", "dist"],
            delimiter="\t",
        )

    return {
        "pdb": pdb,
        "chain": chain,
        "model": model,
        "config_variant": config_variant,
        "ref_peptide_chains": row.ref_peptide_chains,
        "model_peptide_chains": row.model_peptide_chains,
        "ref_receptor_chains": row.ref_receptor_chains,
        "model_receptor_chains": row.model_receptor_chains,
        "ref_ligand_chains": row.ref_ligand_chains,
        "model_ligand_chains": row.model_ligand_chains,
        "ref_chain_source": ref_src,
        "model_chain_source": model_src,
        "lig_rmsd": best["lig_rmsd"],
        "pocket_rmsd": pocket_rmsd,
        **irmsd_info,
        "residue_match_mode": match_mode,
        "n_peptide_residues": ref_top["n_residues"],
        "n_peptide_bonds": ref_top["n_bonds"],
        "n_bond_diff": int(n_bond_diff),
        "ref_caps_excluded": ref_caps,
        "model_caps_excluded": model_caps,
        "n_ref_peptide_atoms": int(len(ref_peptide_atoms)),
        "n_model_peptide_atoms": int(n_model_atoms),
        "n_paired_atoms": int(len(best["ref_idx"])),
        "peptide_coverage": float(peptide_coverage),
        "n_ref_only_atoms": n_ref_only,
        "n_model_only_atoms": n_model_only,
        "n_ref_pocket_atoms": n_ref_pocket,
        "n_pocket_atoms": int(len(ref_pocket_idx)),
        "pocket_coverage": float(pocket_coverage),
        "n_correspondences": len(candidates),
        "receptor_match_methods": match_methods,
        "ref_topology": ref_top,
        "model_topology": model_top,
        "dropped_peptide_atoms": best["dropped"],
    }