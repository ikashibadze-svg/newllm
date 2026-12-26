import numpy as np

from structural_decode import StructuralMemory, utf8_allowed_next


def test_utf8_ascii_allows_printable_and_newline():
    allowed = utf8_allowed_next(b"abc")
    assert allowed[ord(" ")]
    assert allowed[ord("\n")]
    assert not allowed[0x80]
    assert not allowed[0xFF]


def test_utf8_multibyte_requires_continuation():
    allowed = utf8_allowed_next(b"caf\xc3")
    assert allowed[0xA9]
    assert not allowed[ord("A")]


def test_v6_selects_sufficient_context():
    memory = StructuralMemory.__new__(StructuralMemory)
    memory.counts1 = np.zeros((256, 256), dtype=np.uint32)
    memory.counts2 = np.zeros((65536, 256), dtype=np.uint32)
    # Order-1 context is the last byte of prefix (b), not the first byte (a).
    memory.counts1[ord("b"), ord(" ")] = 100
    memory.counts1[ord("b"), ord("c")] = 1
    memory.counts2[ord("a") * 256 + ord("b"), ord("c")] = 100
    order, counts = memory.select_v6_context(b"ab", min_support=3, max_entropy=1.0)
    assert order == 1
    assert int(counts[ord(" ")]) == 100
