import re

from rdkit import Chem

_PT = Chem.GetPeriodicTable()
elems = [_PT.GetElementSymbol(an) for an in range(1, 119)]
elems.sort(key=lambda x: 3 - len(x))
ALL_ALIPHATIC = r"|".join(elems)
ALL_AROMATIC = ALL_ALIPHATIC.lower()

BRACKETS = r"\[[^]]+]"  # should be: isotope? symbol chiral? hcount? charge? class?
ALIPHATIC = r"Br?|Cl?|Se|Si|S|N|O|P|F|I"
AROMATIC = r"b|c|n|o|s|p"
BONDS = r"-|=|#|\$|:|\\|/"
BRANCH = r"\(|\)"
LABELS = r"%\d{2}|\d"
MISC = r"\.|\*"  # these should not be needed
SMILES_TOKENS_REGEX = re.compile(
    rf"({BRACKETS}|{ALIPHATIC}|{AROMATIC}|{BONDS}|{BRANCH}|{LABELS}|{MISC})"
)

ALL_SMILES_TOKENS_REGEX = re.compile(
    rf"({BRACKETS}|{ALL_ALIPHATIC}|{ALL_AROMATIC}|{BONDS}|{BRANCH}|{LABELS}|{MISC})"
)
