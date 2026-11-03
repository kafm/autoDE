from typing import Callable, Optional, Dict, List, Any
from dataclasses import dataclass, replace
import os, csv, time
import tempfile
import pandas as pd
from autode.lpsge.auto_de import ProblemInstance, search_optimizer, run_auto_de
from autode.experiment.experiment import Experiment as EvaluationExperiment
from autode.experiment.seeds import load_seed_schedule, read_seed_schedule

@dataclass
class ExperimentRunResult:
    data: List[Dict[str, Any]]
    done: bool = False

class ExperimentRunnable:
    def __init__(
        self,
        filename: str,
        experiment_callback: Callable[[], ExperimentRunResult], 
        name: Optional[str] = None
    ): 
        self._filename = filename
        self._name = name if name is not None else filename
        self._experiment_callback = experiment_callback
        self._headers = None
        self._mode = "a"

    def _df(self):
       #try:
        if not self._is_file_empty():
            return pd.read_csv(self._filename)
        #except EmptyDataError:
        #    pass
       

    def count_by(self, callback: Callable[[Optional[pd.DataFrame]], int]):
        df = self._df()
        if df is None:
            return 0
        return callback(df)
    
    def get_row(self, selector: Callable[[pd.DataFrame], pd.Series]) -> Optional[pd.Series]:
        try:
            df = self._df()
            if df is not None:
                return selector(df)
        except IndexError:
            pass
        return None
    
    def find_any(self, callback: Callable[[Optional[pd.DataFrame]], Any]):
        df = self._df()
        if df is None:
            return 0
        return callback(df)
       

    def _do_run(self, num_exp = 1):
        #istart = time.time()
        res:ExperimentRunResult = self._experiment_callback()
        if res.data is not None:
            #print(f"Starting sample no {num_exp} for experiment {self._name}")
            self._save_results(res.data)
            #iend = time.time()
            #print(f"Ended sample no {num_exp} after {(iend - istart)/60} minutes")
        if not res.done:
            self._do_run(num_exp=num_exp+1)
        

    def run(self):
        self._init_csv()
        gstart = time.time()
        print(f"Starting experiment {self._name}")
        self._do_run()
        gend = time.time()
        print(f"Ended experiment after {(gend - gstart)/60} minutes")
    
    def _save_results(self, data: List[Dict[str, Any]]):
        if len(data) == 0:
            return
        if self._headers is None:
            self._headers = list(data[0].keys())
        added_headers = [key for item in data for key in item if key not in self._headers]
        if added_headers and not self._is_file_empty():
            self._headers += list(dict.fromkeys(added_headers))
            with open(self._filename, newline="") as file:
                old_rows = list(csv.DictReader(file))
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", newline="", delete=False,
                    dir=os.path.dirname(os.path.abspath(self._filename)),
                ) as file:
                    temporary_path = file.name
                    writer = csv.DictWriter(file, fieldnames=self._headers)
                    writer.writeheader()
                    writer.writerows(old_rows)
                os.replace(temporary_path, self._filename)
            finally:
                if temporary_path and os.path.exists(temporary_path):
                    os.unlink(temporary_path)
        with open(self._filename, mode=self._mode, newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self._headers)
            if self._mode == "w":
                writer.writeheader()
                self._mode = "a"
            writer.writerows(data)

    def _init_csv(self):
        if self._is_file_empty():
            self._mode = "w" 
        else:
            self._restore_save_point()

    def _is_file_empty(self):
        return not os.path.exists(self._filename) or os.path.getsize(self._filename) == 0

    def _restore_save_point(self):
        rows = None
        with open(self._filename, mode="r") as file:
            reader = csv.reader(file)
            rows = list(reader)
        if not rows:
                return 
        self._headers = rows[0]

@dataclass
class ExperimentProblems:
    train: List[ProblemInstance]
    test: Optional[List[ProblemInstance]] = None

@dataclass
class ExperimentState:
    run_cnt: int = 0
    traning_set: Optional[str] = None
    problems: Optional[ExperimentProblems] = None 
    test_algo: Optional[str] = None 
    train_experiment: Optional[ExperimentRunnable] = None
    test_experiment: Optional[EvaluationExperiment] = None


class Experiment:
    def __init__(
        self,
        name: str,
        problems: Dict[str, ExperimentProblems],
        parameters_file: str, 
        popsize: int, 
        max_experiments: int = 51,
        pmin: int = 2,
        elitesize: int = 2,
        rmethod:str ="kruns", 
        nruns: int = 5, 
        test_seed_file: Optional[str | Dict[int, str]] = None,
        shrink_population: bool = True,
        convergence_callback: Optional[Callable[[dict], None]] = None,
        search_strategy: str = "psge",
        generations: Optional[int] = None,
        max_design_evals: Optional[int] = None,
    ):
        self._name = name
        self._max_experiments = max_experiments
        self._problems = problems
        self._parameters_file = parameters_file
        self._popsize = popsize
        self._pmin = pmin
        self._elitesize = elitesize
        self._nruns = nruns
        self._rmethod = rmethod
        self._shrink_population = shrink_population
        self._convergence_callback = convergence_callback
        self._search_strategy = search_strategy
        self._generations = generations
        self._max_design_evals = max_design_evals
        # A single file uses full problem keys; dimension-specific competitor
        # files may use bare problem names (e.g. F1).
        self._test_seed_file = test_seed_file

    def run(self):
        state = ExperimentState()
        for name, problems in self._problems.items():
            state.traning_set = name
            state.problems = problems
            self._train(state)
            self._test(state)

        
    def _train(self, state:ExperimentState):
        seeds = load_seed_schedule(
            f"{self._name}_train.csv", [state.traning_set], 1, nbits=32
        )
        seed = seeds[state.traning_set][0]
        def experiment_callback()->ExperimentRunResult:
            res = search_optimizer(
                problems=state.problems.train,
                parameters_file=self._parameters_file, 
                popsize=self._popsize,
                nruns=self._nruns,
                elitesize=self._elitesize,
                seed=seed,
                pmin=self._pmin,
                rmethod=self._rmethod,
                shrink_population=self._shrink_population,
                convergence_callback=self._convergence_callback,
                search_strategy=self._search_strategy,
                generations=self._generations,
                max_design_evals=self._max_design_evals,
            )
            return ExperimentRunResult(data=[{
                "problem": state.traning_set,
                "genotype": res["genotype"],
                "phenotype": res["phenotype"],
                "error": res["fitness"],
                "runtime(s)": res["runtime"],
                "runtime(g)": res["num_g"],
                "runtime(fes)": res["num_evals"],
                "pinit": self._popsize,
                "seed": seed,
            }], done=True)
        state.train_experiment = ExperimentRunnable(
            filename=f"{self._name}_train.csv",
            experiment_callback=experiment_callback)
        algo_cnt = state.train_experiment.count_by(lambda df: df["problem"].eq(state.traning_set).sum())
        if algo_cnt == 0:
            print(f"[{self._name}] Traning for {state.traning_set}")
            state.train_experiment.run()
        algo_cnt = state.train_experiment.count_by(lambda df: df["problem"].eq(state.traning_set).sum())
        algo = state.train_experiment.get_row(lambda df: df.loc[df["problem"] == state.traning_set, "phenotype"].iloc[0])
        if algo is None:
            raise ValueError(f"At this point algo cannot be None {algo_cnt}")
        state.test_algo = algo

    def _test(self, state:ExperimentState):
        problems = {}
        test_set = state.problems.train if state.problems.test is None else state.problems.test
        for problem in test_set:
            name = state.traning_set if problem.name is None else problem.name
            key = f"{name}_{problem.ndims}D"
            if key in problems:
                raise ValueError(f"Duplicate post-training problem: {key}")
            problems[key] = problem

        seed_schedule = None
        if self._test_seed_file is not None:
            seed_schedule = {}
            sources = {}
            for key, problem in problems.items():
                source = self._test_seed_file
                if isinstance(source, dict):
                    if problem.ndims not in source:
                        raise ValueError(f"No test seed file for dimension {problem.ndims}")
                    source = source[problem.ndims]
                if source not in sources:
                    sources[source] = read_seed_schedule(source)
                seeds = sources[source]
                source_key = key
                if source_key not in seeds and isinstance(self._test_seed_file, dict):
                    source_key = state.traning_set if problem.name is None else problem.name
                if source_key not in seeds or len(seeds[source_key]) < self._max_experiments:
                    raise ValueError(f"Test seed file {source} needs {self._max_experiments} seeds for {key}")
                seed_schedule[key] = list(seeds[source_key])

        phenotype = state.test_algo
        def evaluate(problem, *, seed):
            return run_auto_de(phenotype, replace(problem, seed=seed))

        state.test_experiment = EvaluationExperiment(
            filename=f"{self._name}_test.csv",
            algos={f"AUTO_{state.traning_set}": evaluate},
            problems=problems,
            max_experiments=self._max_experiments,
            seed_schedule=seed_schedule,
            resume_by_pair=True,
        )
        print(f"[{self._name}] Testing for {state.traning_set}")
        state.test_experiment.run()

