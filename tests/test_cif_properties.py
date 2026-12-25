"""Generated input: any table written as CIF reads back, and no bytes crash the reader."""

import contextlib

import pytest

pytest.importorskip("hypothesis")

import crimm_core as cc
from crimm_core import cif
from hypothesis import example, given, settings
from hypothesis import strategies as st

texts = st.text(
    st.characters(min_codepoint=32, max_codepoint=0x2FF, blacklist_characters="\x7f\x85\xa0")
)


def quote(value: str | None) -> str:
    """Write a value so that it can only be read one way."""
    if value is None:
        return "?"
    if "\n" not in value:
        for mark in "'\"":
            if mark + " " not in value and not value.endswith(mark):
                return f"{mark}{value}{mark}"
    return f"\n;{value}\n;"


@given(st.lists(st.tuples(st.none() | texts, st.none() | texts), min_size=1, max_size=8))
@example([("?", "."), (None, "_tag"), ("data_x", "loop_"), ("#", ";")])
def test_values_survive_a_round_trip(rows):
    body = "\n".join(" ".join(quote(v) for v in row) for row in rows)
    block = cif.parse(f"data_t\nloop_\n_c.a\n_c.b\n{body}\n".encode()).blocks[0]
    assert block["c"].rows("a", "b") == [list(row) for row in rows]


@settings(max_examples=2000)
@given(
    st.lists(
        st.sampled_from(
            [
                "data_a",
                "loop_",
                "save_",
                "save_f",
                "_c.a",
                "_c.b",
                "_d",
                "1",
                "?",
                "'",
                '"',
                ";",
                "\n",
                "\n;",
                " ",
                "#",
                "\r\n",
                "\0",
                "global_",
                "\ufeff",
            ]
        ),
        max_size=30,
    )
)
def test_any_text_is_read_or_refused(pieces):
    try:
        document = cif.parse("".join(pieces).encode())
    except cc.CifError as error:
        assert str(error).startswith("line ")
    else:
        for block in document.blocks:
            for category in block.categories:
                table = block[category]
                assert all(len(table.codes(c)[0]) == len(table) for c in table.columns)


@given(st.binary(max_size=200))
def test_any_bytes_are_read_or_refused(data):
    with contextlib.suppress(cc.CifError):
        cif.parse(b"data_x\n" + data)
