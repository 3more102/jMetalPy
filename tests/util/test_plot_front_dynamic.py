from jmetal.core.solution import FloatSolution
from jmetal.problem.multiobjective.fda import FDA1
from jmetal.util.observer import PlotFrontToFileObserver


class TestPlotFrontToFileObserver:
    def test_should_save_dynamic_problem_front_using_problem_name(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MPLBACKEND", "Agg")
        problem = FDA1()
        solution = FloatSolution([], [], 2)
        solution.objectives = [0.5, 0.3]
        output = tmp_path / "plots"
        observer = PlotFrontToFileObserver(str(output), step=1)

        observer.update(PROBLEM=problem, SOLUTIONS=[solution], EVALUATIONS=1,
                        TERMINATION_CRITERIA_IS_MET=True)

        file = output / "front-1.eps"
        assert file.read_text().startswith("%!PS-Adobe")
        assert observer.counter == 1
        assert observer.last_front == [solution]
