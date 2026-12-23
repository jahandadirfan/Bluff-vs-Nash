"""The dirty flag: could the working tree's changes alter a result made at the recorded commit?"""

from bluffnash.provenance import is_dirty


def test_a_clean_tree_is_not_dirty() -> None:
    assert not is_dirty("")


def test_a_changed_source_file_is_dirty() -> None:
    assert is_dirty(" M src/bluffnash/eval/run.py\n")


def test_an_untracked_file_outside_reports_is_dirty() -> None:
    assert is_dirty("?? configs/new.yaml\n")


def test_regenerated_reports_alone_are_not_dirty() -> None:
    # A pipeline rewrites reports/ as it goes; later steps must still record a clean commit.
    status = (
        " M reports/equilibrium.md\n?? reports/figures/results_returns.png\n?? reports/results.md\n"
    )
    assert not is_dirty(status)


def test_a_report_change_beside_a_source_change_is_dirty() -> None:
    assert is_dirty(" M reports/equilibrium.md\n M src/bluffnash/results.py\n")


def test_a_rename_out_of_reports_is_dirty() -> None:
    assert is_dirty("R  reports/old.md -> docs/old.md\n")


def test_a_first_line_with_its_leading_space_stripped_is_still_read() -> None:
    # provenance() strips git's output, which removes the first line's leading space.
    assert not is_dirty("M reports/equilibrium.md\n?? reports/results.md")
    assert is_dirty("M src/bluffnash/results.py")
