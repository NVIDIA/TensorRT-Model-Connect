# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Protein atom37 labels in published checkpoint class order.

Source: nvidia/RFD4-Proteina-prep@c99a272df90566bbcabf4af0e06bb26e58d704b9,
resources/aa_rna_dna_glycan_ncaa.yaml. Slot order is checkpoint semantics.
"""

PROTEIN_ATOMS = {
    "ALA": "N CA C CB O - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - OXT",
    "ARG": "N CA C CB O CG - - - - - CD - - - - - - - - - - - NE - - - - - NH1 NH2 - CZ - - - OXT",
    "ASN": "N CA C CB O CG - - - - - - - - - ND2 OD1 - - - - - - - - - - - - - - - - - - - OXT",
    "ASP": "N CA C CB O CG - - - - - - - - - - OD1 OD2 - - - - - - - - - - - - - - - - - - OXT",
    "CYS": "N CA C CB O - - - - - SG - - - - - - - - - - - - - - - - - - - - - - - - - OXT",
    "GLN": "N CA C CB O CG - - - - - CD - - - - - - - - - - - - - NE2 OE1 - - - - - - - - - OXT",
    "GLU": "N CA C CB O CG - - - - - CD - - - - - - - - - - - - - - OE1 OE2 - - - - - - - - OXT",
    "GLY": "N CA C - O - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - OXT",
    "HIS": "N CA C CB O CG - - - - - - - CD2 ND1 - - - - - CE1 - - - - NE2 - - - - - - - - - - OXT",
    "ILE": "N CA C CB O - CG1 CG2 - - - - CD1 - - - - - - - - - - - - - - - - - - - - - - - OXT",
    "LEU": "N CA C CB O CG - - - - - - CD1 CD2 - - - - - - - - - - - - - - - - - - - - - - OXT",
    "LYS": "N CA C CB O CG - - - - - CD - - - - - - - CE - - - - - - - - - - - - - - - NZ OXT",
    "MET": "N CA C CB O CG - - - - - - - - - - - - SD CE - - - - - - - - - - - - - - - - OXT",
    "PHE": "N CA C CB O CG - - - - - - CD1 CD2 - - - - - - CE1 CE2 - - - - - - - - - - CZ - - - OXT",
    "PRO": "N CA C CB O CG - - - - - CD - - - - - - - - - - - - - - - - - - - - - - - - OXT",
    "SER": "N CA C CB O - - - OG - - - - - - - - - - - - - - - - - - - - - - - - - - - OXT",
    "THR": "N CA C CB O - - CG2 - OG1 - - - - - - - - - - - - - - - - - - - - - - - - - - OXT",
    "TRP": "N CA C CB O CG - - - - - - CD1 CD2 - - - - - - - CE2 CE3 - NE1 - - - CH2 - - - - CZ2 CZ3 - OXT",
    "TYR": "N CA C CB O CG - - - - - - CD1 CD2 - - - - - - CE1 CE2 - - - - - - - - - OH CZ - - - OXT",
    "VAL": "N CA C CB O - CG1 CG2 - - - - - - - - - - - - - - - - - - - - - - - - - - - - OXT",
    "UNK": "N CA C - O - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -",
}
