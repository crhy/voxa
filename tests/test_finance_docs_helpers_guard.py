"""Never-tested spoken/label helpers in voxa/agent/finance_docs.py.

The tool entry points (_sort_handler, _undo_handler, _count_handler) and
kind_of are already guarded by tests/test_finance_docs_tools.py, but the four
pure helpers they reach - folder_name, normalize_kind, spoken_sort and
spoken_undo - had ZERO word-boundary references in tests/ at this tip. (The
module's spoken_count shares its name with calendar_local's already-guarded
spoken_count, and _join is pinned indirectly through spoken_sort here and
directly in traveldocs' own guard test, so neither is re-guarded.)

This guards what those helpers measure at their boundaries: folder_name returns
the KINDS label for each of the five kinds and raises KeyError on an unknown
kind (the KeyError is the contract, not a fallback); normalize_kind folds each
alias group (singular/plural), both "bank statement" spellings onto
"statement", and returns unknown text whitespace-normalised and lower-cased;
spoken_sort says "Nothing to file." when empty, keeps the total word "documents"
fixed for every total, takes singular/plural words from PLURAL, sorts by kind and
joins two/three parts with the comma-then-"and" shape; spoken_undo says "Nothing
to undo." at 0 and keeps the fixed plural "documents" for 1 and n>1.

Measured at the tip (re-probed in the task): folder_name("invoice") ->
"Invoices", folder_name("nope") -> KeyError; normalize_kind("  InvoiceS ") ->
"invoice", normalize_kind("BANK STATEMENTS") -> "statement",
normalize_kind("Hello World") -> "hello world"; spoken_sort({}) -> "Nothing to
file.", spoken_sort({"invoice":1}) -> "I filed 1 documents: 1 invoice.",
spoken_sort({"invoice":2,"receipt":3}) -> "I filed 5 documents: 2 invoices and
3 receipts.", spoken_sort({"warranty":1,"tax":2,"statement":3}) -> "I filed 6
documents: 3 statements, 2 tax documents and 1 warranty."; spoken_undo(0) ->
"Nothing to undo.", spoken_undo(1) -> "I moved 1 documents back.". Pure
in-memory, no filesystem, no network, no GTK, no audio, no display.
"""

from __future__ import annotations

import pytest

from voxa.agent import finance_docs


# --- folder_name ------------------------------------------------------------


def test_folder_name_maps_every_kind_to_its_label():
    assert finance_docs.folder_name("invoice") == "Invoices"
    assert finance_docs.folder_name("receipt") == "Receipts"
    assert finance_docs.folder_name("warranty") == "Warranties"
    assert finance_docs.folder_name("tax") == "Tax"
    assert finance_docs.folder_name("statement") == "Statements"


def test_folder_name_unknown_kind_raises_keyerror():
    with pytest.raises(KeyError):
        finance_docs.folder_name("nope")


# --- normalize_kind ---------------------------------------------------------


def test_normalize_kind_invoice_alias_group():
    assert finance_docs.normalize_kind("  InvoiceS ") == "invoice"
    assert finance_docs.normalize_kind("invoice") == "invoice"
    assert finance_docs.normalize_kind("invoices") == "invoice"


def test_normalize_kind_receipt_alias_group():
    assert finance_docs.normalize_kind("receipt") == "receipt"
    assert finance_docs.normalize_kind("receipts") == "receipt"


def test_normalize_kind_warranty_alias_group():
    assert finance_docs.normalize_kind("warranty") == "warranty"
    assert finance_docs.normalize_kind("warranties") == "warranty"


def test_normalize_kind_tax_alias_group():
    assert finance_docs.normalize_kind("tax") == "tax"


def test_normalize_kind_statement_alias_group():
    assert finance_docs.normalize_kind("statement") == "statement"
    assert finance_docs.normalize_kind("statements") == "statement"


def test_normalize_kind_both_bank_statement_spellings():
    assert finance_docs.normalize_kind("bank statement") == "statement"
    assert finance_docs.normalize_kind("BANK STATEMENTS") == "statement"


def test_normalize_kind_unknown_text_is_normalised_lower_case():
    assert finance_docs.normalize_kind("Hello World") == "hello world"
    assert finance_docs.normalize_kind("  Weird    Spacing  ") == "weird spacing"


# --- spoken_sort ------------------------------------------------------------


def test_spoken_sort_empty_is_nothing_to_file():
    assert finance_docs.spoken_sort({}) == "Nothing to file."


def test_spoken_sort_singular_kind_with_fixed_documents_total():
    # The total word "documents" stays fixed even when the total is 1.
    assert finance_docs.spoken_sort({"invoice": 1}) == "I filed 1 documents: 1 invoice."


def test_spoken_sort_two_kinds_join_with_and_no_comma():
    assert (
        finance_docs.spoken_sort({"invoice": 2, "receipt": 3})
        == "I filed 5 documents: 2 invoices and 3 receipts."
    )


def test_spoken_sort_three_kinds_sort_and_use_comma_then_and():
    # kinds sorted (statement, tax, warranty); plural words come from PLURAL.
    assert (
        finance_docs.spoken_sort({"warranty": 1, "tax": 2, "statement": 3})
        == "I filed 6 documents: 3 statements, 2 tax documents and 1 warranty."
    )


def test_spoken_sort_output_is_independent_of_insertion_order():
    a = finance_docs.spoken_sort({"warranty": 1, "tax": 2, "statement": 3})
    b = finance_docs.spoken_sort({"statement": 3, "tax": 2, "warranty": 1})
    assert a == b


def test_spoken_sort_singular_and_plural_words_come_from_plural_table():
    assert finance_docs.spoken_sort({"warranty": 1}) == "I filed 1 documents: 1 warranty."
    assert finance_docs.spoken_sort({"warranty": 2}) == "I filed 2 documents: 2 warranties."
    assert finance_docs.spoken_sort({"tax": 1}) == "I filed 1 documents: 1 tax document."
    assert finance_docs.spoken_sort({"tax": 2}) == "I filed 2 documents: 2 tax documents."


# --- spoken_undo ------------------------------------------------------------


def test_spoken_undo_zero_is_nothing_to_undo():
    assert finance_docs.spoken_undo(0) == "Nothing to undo."


def test_spoken_undo_one_keeps_fixed_plural_documents():
    assert finance_docs.spoken_undo(1) == "I moved 1 documents back."


def test_spoken_undo_many_keeps_fixed_plural_documents():
    assert finance_docs.spoken_undo(4) == "I moved 4 documents back."
