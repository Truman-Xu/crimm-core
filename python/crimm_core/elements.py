"""Facts about the chemical elements."""

_ALL = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As "
    "Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu "
    "Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np "
    "Pu Am Cm Bk Cf Es Fm "
)
_NONMETALS = "H He B C N O F Ne Si P S Cl Ar Ge As Se Br Kr Sb Te I Xe At Rn"

SYMBOLS = tuple(_ALL.split())
ATOMIC_NUMBER = {symbol: i for i, symbol in enumerate(SYMBOLS, 1)} | {"D": 1}
METALS = frozenset(SYMBOLS) - frozenset(_NONMETALS.split())
# Metals that bind a neutral hydroxyl or thiol rather than displace its proton.
WEAKLY_BINDING = frozenset("Li Na K Rb Cs Mg Ca Sr Ba".split())  # noqa: SIM905
