import pytest

from jmetal.util.solution import read_solutions


class TestReadSolutions:
    @pytest.mark.parametrize("separator", ["\n", " \n", "\t\n", " \t \n"])
    def test_should_skip_whitespace_only_rows(self, tmp_path, separator):
        file = tmp_path / "front.txt"
        file.write_text(separator + "1.5 2\n" + separator + "-3 4.25\n" + separator)

        result = read_solutions(str(file))

        assert [s.objectives for s in result] == [[1.5, 2.0], [-3.0, 4.25]]

    def test_should_return_no_solutions_for_blank_file(self, tmp_path):
        file = tmp_path / "empty.txt"
        file.write_text("\n \t\n")

        result = read_solutions(str(file))

        assert result == []

    def test_should_reject_invalid_nonempty_row(self, tmp_path):
        file = tmp_path / "invalid.txt"
        file.write_text("\nnot-a-number\n")

        with pytest.raises(ValueError):
            read_solutions(str(file))
