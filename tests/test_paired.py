import pytest

from spider import paired, score_parts


def test_paired_joins_an_arms_parts_and_pairs_its_arenas(tmp_path, capsys):
    head = "world\tseed\tfitness\tlived\n"
    (tmp_path / "base-0.tsv").write_text(head + "nominal\t1\t0.5\t1800\nnominal\t2\t0.1\t900\n")
    (tmp_path / "base-1.tsv").write_text(head + "nominal\t3\t-0.2\t600\n")
    (tmp_path / "new.tsv").write_text(head + "nominal\t3\t0.2\t1800\nnominal\t2\t0.1\t900\nnominal\t1\t0.4\t1800\n"
                                      "nominal\t9\t5\t1800\nrobust\t1\t0\t1800\n")
    paired.main([str(tmp_path / name) for name in ("base-0.tsv", "base-1.tsv", "new.tsv")])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("nominal new - base on 3 arenas: +0.100 ± 0.153 (0.233 against 0.133), "
                               "better on 1, worse on 1; lived +400 s")


def test_paired_keeps_a_lone_flats_run_and_runs_named_alike_in_two_directories_apart(tmp_path, capsys):
    head = "world\tseed\tfitness\tlived\n"
    for run, fitness in (("exp95", 0.1), ("exp96", 0.4)):
        (tmp_path / run).mkdir()
        (tmp_path / run / "teacher-4.tsv").write_text(head + f"nominal\t1\t{fitness}\t1800\nnominal\t2\t0\t900\n")
    paired.main([str(tmp_path / run / "teacher-4.tsv") for run in ("exp95", "exp96")])
    assert capsys.readouterr().out.startswith("nominal exp96/teacher-4 - exp95/teacher-4 on 2 arenas: +0.150")


def test_paired_does_not_join_flats_runs_that_ran_the_same_arenas_as_parts(tmp_path, capsys):
    head = "world\tseed\tfitness\tlived\n"
    for flat, fitness in ((2, 0.5), (4, 0.2)):
        (tmp_path / f"teacher-{flat}.tsv").write_text(head + f"nominal\t1\t{fitness}\t1800\n")
    paired.main([str(tmp_path / f"teacher-{flat}.tsv") for flat in (2, 4)])
    assert capsys.readouterr().out.startswith("nominal teacher-4 - teacher-2 on 1 arenas: -0.300")


def test_paired_takes_files_joined_with_plus_as_one_arm_their_mean_on_the_arenas_all_ran(tmp_path, capsys):
    head = "world\tseed\tfitness\tlived\n"
    (tmp_path / "teacher.tsv").write_text(head + "nominal\t1\t0.0\t1800\nnominal\t2\t0.0\t1800\n")
    (tmp_path / "pupil-s1.tsv").write_text(head + "nominal\t1\t0.2\t1800\nnominal\t2\t0.4\t600\n")
    (tmp_path / "pupil-s2.tsv").write_text(head + "nominal\t1\t0.6\t1800\nnominal\t2\t0.0\t1200\nnominal\t3\t9\t1800\n")
    paired.main([str(tmp_path / "teacher.tsv"), "+".join(str(tmp_path / f"pupil-s{s}.tsv") for s in (1, 2))])
    assert capsys.readouterr().out.startswith("nominal pupil-s1 (mean of 2) - teacher on 2 arenas: +0.300 ± 0.100 "
                                              "(0.300 against 0.000), better on 2, worse on 0; lived -450 s")


def test_paired_cells_pairs_each_cell_both_arms_ran_then_averages_over_the_cells(tmp_path, capsys):
    head = "world\tseed\tfitness\tlived\n"
    for cell, fitness, lived in (("home", (0.2, 0.4), (1800, 600)), ("2", (-0.1, 0.1), (1800, 1800))):
        (tmp_path / f"a-{cell}.tsv").write_text(head + "nominal\t1\t0\t1800\nnominal\t2\t0\t1800\n")
        (tmp_path / f"b-{cell}.tsv").write_text(head + "".join(f"nominal\t{s}\t{f}\t{t}\n"
                                                                for s, f, t in zip((1, 2), fitness, lived)))
    (tmp_path / "a-4.tsv").write_text(head + "nominal\t1\t9\t1800\nnominal\t2\t9\t1800\n")
    paired.main(["--cells", str(tmp_path / "a-{}.tsv"), str(tmp_path / "b-{}.tsv")])
    # Cells home +0.3 ± 0.1 and 2 +0.0 ± 0.1: their mean, the error sqrt(0.1² + 0.1²) / 2; flat 4 has no b.
    assert capsys.readouterr().out.splitlines() == [
        "nominal b-{} - a-{} over 2 cells, 4 arenas: fitness +0.150 ± 0.071, cells won 1, lost 0; lived -300 ± 300 s",
        "    2 +0.000 ± 0.100, home +0.300 ± 0.100*"]


def test_paired_cells_names_the_columns_when_asked_for_one_the_tables_lack(tmp_path):
    for arm in "ab":
        (tmp_path / f"{arm}-home.tsv").write_text("world\tseed\tfitness\tseen\nnominal\t1\t0\t0.5\n")
    with pytest.raises(SystemExit, match="looked not in every table; the columns: fitness, seen"):
        paired.main(["--cells", "--columns", "fitness,looked", str(tmp_path / "a-{}.tsv"), str(tmp_path / "b-{}.tsv")])


def test_paired_cells_pairs_the_energy_gained_apart_from_the_prices(tmp_path, capsys):
    # Experiment 138: 1.0 blows more read as 0.1 of the fitness lost, but a blow is priced by its weight (hits), and
    # these cost 0.018: the loss was in the energy gained (offspring + end - start).
    head = "world\tseed\tfitness\toffspring\tend\tstart\n"
    (tmp_path / "a-home.tsv").write_text(head + "nominal\t1\t1.0\t1.0\t0.5\t0.5\nnominal\t2\t1.0\t1.0\t0.5\t0.5\n")
    (tmp_path / "b-home.tsv").write_text(head + "nominal\t1\t1.1\t1.5\t0.5\t0.5\nnominal\t2\t1.5\t1.5\t0.7\t0.5\n")
    paired.main(["--cells", "--columns", "fitness,gained", str(tmp_path / "a-{}.tsv"), str(tmp_path / "b-{}.tsv")])
    assert "fitness +0.300 ± 0.200, cells won 0, lost 0; gained +0.600 ± 0.100" in capsys.readouterr().out


def test_score_parts_takes_the_error_over_all_the_parts_arenas_from_their_tables(tmp_path, capsys):
    head = "world\tseed\tfitness\tlived\n"
    for part, (first, a, b) in enumerate(((1, 1.0, 2.0), (3, 3.0, 6.0))):
        mean, err = (a + b) / 2, abs(a - b) / 2 / 2 ** 0.5
        (tmp_path / f"arm-{part}.txt").write_text(f"nominal  test {mean:.3f} ± {err:.3f}: lived 1800 s of 1800, "
                                                  "2.0 meals at 1.0 chargers; awake 500 s, asleep 1300 s\n")
        (tmp_path / f"arm-{part}.tsv").write_text(head + f"nominal\t{first}\t{a}\t1800\n"
                                                         f"nominal\t{first + 1}\t{b}\t1800\n")
    paths = [str(tmp_path / f"arm-{part}.txt") for part in (0, 1)]
    score_parts.main(paths)
    assert "3.00 ± 0.94 (2 parts, 4 arenas)" in capsys.readouterr().out
    (tmp_path / "arm-1.tsv").unlink()
    score_parts.main(paths)
    assert "3.00 ± 0.56 (2 parts; the error within them only)" in capsys.readouterr().out
