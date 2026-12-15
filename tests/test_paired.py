from spider import paired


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
