from prepare_data import clean_paper


def test_clean_paper_normalizes_whitespace_and_null_bytes():
    cleaned = clean_paper("Title\r\n\r\nA  scientific\x00   sentence.\n\n\nNext line.")
    assert cleaned == "Title\n\nA scientific sentence.\n\nNext line."


def test_clean_paper_removes_trailing_references():
    cleaned = clean_paper("Paper title\n\nMain scientific content.\n\nReferences\n[1] A paper.")
    assert cleaned == "Paper title\n\nMain scientific content."


def test_clean_paper_preserves_references_when_requested():
    text = "Paper title\n\nReferences\n[1] A paper."
    assert "A paper" in clean_paper(text, strip_references=False)
