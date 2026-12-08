import argparse
import os
import os
import time
import json
import traceback
import random
from pathlib import Path

from gepa_artifact.utils.capture_stream_logger import Logger
from .experiment_configs import BASE_EXPERIMENT_DIR, get_benchmarks, get_optimizers, get_max_invocations

# The directory real runs go to when GEPA_EXPERIMENT_DIR is not set (same as experiment_configs.py).
DEFAULT_EXPERIMENT_DIR = (Path(__file__).parent.parent / "experiment_runs_data").resolve()

# Optimizers built on the GEPA class that need the feedback map, logger and run dir. The released check was only
# '"GEPA" in optim_name', which leaves out the Table 3 ablations: Abl-SelectBestCandidate then fails at the start
# with a TypeError. The authors' own replay script (replay_optimization.py) and their released Abl-SelectBestCandidate
# config include it, so this is the condition their runs used; Abl-BeamSearch is ours (Table 3, plan 2.14).
def uses_gepa_setup(optim_name):
    return "GEPA" in optim_name or optim_name in ("Abl-SelectBestCandidate", "Abl-BeamSearch")

def get_metric_call_cap():
    """
    Opt-in cap on GEPA's metric-call budget, for pilots: GEPA_MAX_METRIC_CALLS=<positive int>.
    Returns None when the variable is unset or empty, which keeps the original budgets.
    """
    raw = os.environ.get("GEPA_MAX_METRIC_CALLS", "").strip()
    if not raw:
        return None
    try:
        cap = int(raw)
    except ValueError:
        cap = 0
    if cap <= 0:
        raise ValueError(f"GEPA_MAX_METRIC_CALLS must be a positive integer, got {raw!r}.")
    return cap

# Retriever extension (opt-in, Retriever_Extension_Plan.md). With GEPA_RETRIEVER unset or "bm25" none of the
# functions below changes anything.
def get_retriever():
    """GEPA_RETRIEVER as hover_program reads it (bm25 when unset). Read from the environment, because importing
    hover_program here would import dspy before the run's cache directory is set."""
    return (os.environ.get("GEPA_RETRIEVER") or "bm25").strip().lower()

def check_experiment_dir_retriever(base_dir, retriever):
    """A file RETRIEVER in the experiment directory names the one retriever its runs may use. It is required for runs
    on another retriever than BM25, so a command line that lost its GEPA_RETRIEVER (and silently runs BM25) is refused
    there too. Without the file, BM25 runs behave as before."""
    marker = os.path.join(base_dir, "RETRIEVER")
    if os.path.exists(marker):
        with open(marker) as f:
            expected = f.read().strip().lower()
        if expected != retriever:
            raise ValueError(f"{marker} says {expected!r}, but this run uses GEPA_RETRIEVER={retriever!r} "
                             "(is GEPA_RETRIEVER missing from the command line?)")
    elif retriever != "bm25":
        raise ValueError(f"GEPA_RETRIEVER={retriever} needs the file {marker} containing {retriever!r}, "
                         f"which marks {base_dir} as the directory of {retriever} runs.")

def check_run_retriever(run_dir, retriever):
    """Refuses a run folder whose config.json names another retriever (Table 1 configs have no key: BM25), so a run
    is never skipped as done, backed up or used as a cache source across retrievers."""
    config_file = os.path.join(run_dir, "config.json")
    if os.path.exists(config_file):
        with open(config_file) as f:
            other = json.load(f).get("retriever", "bm25")
        if other != retriever:
            raise ValueError(f"{run_dir} holds a run on {other!r}, not on GEPA_RETRIEVER={retriever!r}: "
                             "use a separate GEPA_EXPERIMENT_DIR for every retriever.")

def _search_functions():
    from gepa_artifact.benchmarks.hover import hover_program
    outer = hover_program.search  # what the programs call (wrapped by the search log if GEPA_SEARCH_LOG is set)
    inner = outer  # the memoized dense search, which carries .dense and .cache_name; its own __wrapped__ is the raw function
    while not hasattr(inner, "dense") and hasattr(inner, "__wrapped__"):
        inner = inner.__wrapped__
    return hover_program, outer, inner

def retriever_provenance(retriever):
    """Retriever fields for config.json, written only for runs on another retriever, so BM25 configs stay as they were."""
    hover_program, _, inner = _search_functions()
    dense = getattr(inner, "dense", None)
    return {
        "retriever": hover_program.RETRIEVER,
        "retriever_memoize_name": getattr(inner, "cache_name", None),
        "dense_index_dir": getattr(dense, "index_dir", None),
        "dense_index_sha256": dense.manifest.get("index_sha256") if dense is not None else None,
        "dense_nprobe": getattr(dense, "nprobe", None),
        "search_log": os.environ.get("GEPA_SEARCH_LOG"),
    }

def load_retriever_now(retriever, program, logger):
    """Checks that the program searches with the requested retriever, then loads the dense index. Loaded lazily, a
    missing or broken index fails inside every example, every score is 0, and a GEPA run loops without spending its
    budget (F57). Loaded here, it stops the run at once."""
    hover_program, outer, inner = _search_functions()
    if hover_program.RETRIEVER != retriever:
        raise RuntimeError(f"hover_program uses {hover_program.RETRIEVER!r}, but GEPA_RETRIEVER={retriever!r}")
    for attr in ("retrieve_k", "retrieve_10"):
        f = getattr(program, attr, None)
        if f is not None and f.func is not outer:
            raise RuntimeError(f"program.{attr} does not call hover_program.search")
    t0 = time.time()
    inner.dense.load()
    logger.log(f"GEPA_RETRIEVER={retriever}: {inner.cache_name}, index {inner.dense.index_dir}, "
               f"loaded in {time.time() - t0:.0f} s, search log {os.environ.get('GEPA_SEARCH_LOG') or '<none>'}")

def write_evaluation_result_to_path(evaluation_result, file_path):
    os.makedirs(file_path, exist_ok=True)
    file_name = f"evaluation_result"
    if evaluation_result.optimizer:
        optimizer_header = "optimizer,optimizer_cost,optimizer_input_tokens,optimizer_output_tokens"
        optimizer_values = (
            f"{evaluation_result.optimizer},{evaluation_result.optimizer_cost},"
            f"{evaluation_result.optimizer_input_tokens},{evaluation_result.optimizer_output_tokens},"
        )
    else:
        optimizer_header = ""
        optimizer_values = ""
    with open(os.path.join(file_path, f"{file_name}.txt"), "w") as f:
        f.write(f"score,cost,input_tokens,output_tokens,{optimizer_header}\n")
        f.write(
            f"{evaluation_result.score},{evaluation_result.cost},{evaluation_result.input_tokens},"
            f"{evaluation_result.output_tokens},{optimizer_values}\n"
        )
    if evaluation_result.optimizer:
        evaluation_result.optimized_program.save(
            os.path.join(file_path, f"optimized_program"),
            save_program=True
        )
    if evaluation_result.optimizer_program_scores:
        with open(
            os.path.join(file_path, f"{file_name}_optimizer_score.txt"), "w"
        ) as f:
            f.write(",".join(evaluation_result.optimizer_program_scores))

def calculate_stats(lm) -> tuple[float, int, int]:
    cost = 0
    input_tokens = 0
    output_tokens = 0
    for i, trace in enumerate(lm.history):
        cost += trace.get("cost", None) or 0
        input_tokens += trace.get("usage", 0).get("prompt_tokens", 0)
        output_tokens += trace.get("usage", 0).get("completion_tokens", 0)

    return cost, input_tokens, output_tokens

def create_lm(lm_config):
    import dspy
    config = lm_config.copy()
    config['model'] = config.pop("new_model_name", config['model'])
    from dspy.clients.lm_local_arbor import ArborProvider
    provider = ArborProvider() if "openai/arbor" in config['model'] else None
    fixed_config = {
        "max_tokens": 16384,  # overriding the dspy defaults
        "timeout": 21600,  # GEPA sends ~70 requests at once; on one gpu they can queue for hours and must not be dropped
        "num_retries": 0,
        "provider": provider,
    }
    # the timeout ends up in the DSPy cache key, and the shipped caches were written without one,
    # so the replay scripts set GEPA_REPLAY_CACHE=1 to drop it again
    if os.environ.get("GEPA_REPLAY_CACHE") == "1":
        fixed_config.pop("timeout")
    config = {k:v for k, v in config.items() if k != "name"}
    return dspy.LM(**config, **fixed_config)


def get_free_port() -> int:
    """
    Return a randomly selected free TCP port on localhost from a selection of 3-4 ports.
    """
    import random
    import socket
    ports = []
    for _ in range(random.randint(5, 10)):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("localhost", 0))
                ports.append(s.getsockname()[1])
        except Exception as e:
            print(f"Error binding to port: {e}")
    return random.choice(ports)

def run_experiment_and_write_results_actual(
    bm_idx,
    benchmark_name,
    num_threads,
    program_idx,
    prog_name,
    opt_idx,
    optim_name,
    lm_config,
    dry_run=False,
    use_cache_from_opt=None,
    seed=0,
):
    base_experiment_dir = BASE_EXPERIMENT_DIR

    # A capped run must never land in the real experiment directory: its evaluation_results/ would make
    # the real run skip as done, and its cache would be reused. Checked before any directory is created.
    metric_call_cap = get_metric_call_cap()
    if metric_call_cap is not None:
        if Path(base_experiment_dir).resolve() == DEFAULT_EXPERIMENT_DIR:
            raise ValueError(
                f"GEPA_MAX_METRIC_CALLS={metric_call_cap} is set, but runs would be written to the default "
                f"experiment directory {DEFAULT_EXPERIMENT_DIR}. Set GEPA_EXPERIMENT_DIR to a separate "
                "pilot directory, or unset GEPA_MAX_METRIC_CALLS for a real run."
            )
        print(f"GEPA_MAX_METRIC_CALLS={metric_call_cap}: GEPA-family budgets are capped (other optimizers are unaffected).")

    # Retriever extension (opt-in, Retriever_Extension_Plan.md): run names carry no retriever, so a run on
    # another retriever must not land in the default directory, nor in a folder holding another retriever's run.
    retriever = get_retriever()
    if retriever != "bm25" and Path(base_experiment_dir).resolve() == DEFAULT_EXPERIMENT_DIR:
        raise ValueError(
            f"GEPA_RETRIEVER={retriever} is set, but runs would be written to the default experiment directory "
            f"{DEFAULT_EXPERIMENT_DIR}. Set GEPA_EXPERIMENT_DIR to a directory for this retriever."
        )
    check_experiment_dir_retriever(base_experiment_dir, retriever)

    lm_name = lm_config["name"]
    print(f"Running {benchmark_name} with {prog_name} and {optim_name} on {lm_name}")
    runs_dir_basepath = os.path.join(base_experiment_dir, "experiment_runs", f"seed_{seed}")
    run_name = f"{benchmark_name}_{prog_name}_{optim_name}_{lm_name}"
    runs_dir = os.path.join(runs_dir_basepath, run_name)
    if retriever != "bm25":
        check_run_retriever(runs_dir, retriever)
        if use_cache_from_opt is not None:
            check_run_retriever(os.path.join(runs_dir_basepath, f"{benchmark_name}_{prog_name}_{use_cache_from_opt}_{lm_name}"), retriever)

    #######################
    # Cache Setup:
    # use_cache_from_opt is used to ensure consistency
    #######################
    cache_dir = os.path.join(base_experiment_dir, "experiment_cache_dirs", f"seed_{seed}", run_name)
    if use_cache_from_opt is None:
        os.makedirs(cache_dir, exist_ok=True)
    else:
        cache_source_run_name = f"{benchmark_name}_{prog_name}_{use_cache_from_opt}_{lm_name}"
        cache_source_cache_subdir = os.path.join("experiment_cache_dirs", f"seed_{seed}", cache_source_run_name)
        cache_source_cache_dir = os.path.join(base_experiment_dir, "experiment_cache_dirs", f"seed_{seed}", cache_source_run_name)
        if not os.path.exists(cache_dir):
            cache_source_run_dir = os.path.join(base_experiment_dir, "experiment_runs", f"seed_{seed}", cache_source_run_name)
            # Now, we will wait indefinitely till the source run has evaluation results ready
            print(f"Waiting for {cache_source_run_dir} to have evaluation results ready...")
            while not os.path.exists(os.path.join(cache_source_run_dir, "evaluation_results")):
                time.sleep(100)
            print(f"Found evaluation results for {cache_source_run_name} in {cache_source_run_dir}.")
            print(f"Copying cache from {cache_source_cache_dir} to {cache_dir}...")
            import shutil
            shutil.copytree(cache_source_cache_dir, cache_dir)
            # Write a small token marker file to indicate this was copied from the source run
            with open(os.path.join(cache_dir, "cache_from_source_run.txt"), "w") as f:
                f.write(f"Copied from {cache_source_cache_dir}")
            print(f"Copied cache from {cache_source_cache_dir} to {cache_dir}. Continuing the current run with the cache from {cache_source_run_name}...")
            assert os.path.exists(os.path.join(cache_dir, ".dspy_cache"))
        else:
            assert os.path.exists(os.path.join(cache_dir, "cache_from_source_run.txt"))
            with open(os.path.join(cache_dir, "cache_from_source_run.txt"), "r") as f:
                assert cache_source_cache_subdir in f.read() # == f"Copied from {cache_source_cache_dir}"

    dspy_cachedir = os.path.join(cache_dir, ".dspy_cache")
    os.environ["DSPY_CACHEDIR"] = dspy_cachedir
    os.environ["DSP_CACHEDIR"] = dspy_cachedir
    os.environ["DSPY_NOTEBOOK_CACHEDIR"] = dspy_cachedir
    os.environ["DSP_NOTEBOOK_CACHEDIR"] = dspy_cachedir
    import dspy

    from gepa_artifact.benchmarks.benchmark import EvaluationResult
    from gepa_artifact.utils.metric_logger import MetricWithLogger, CounterWithLock
    from gepa_artifact.utils.json_default_encoder import json_encoder

    metric_lm_name = lm_config.get("metric_lm_name", lm_config["name"])
    metric_lm = lm_config.get("model", None)

    adapter = dspy.settings.adapter # if "qwen" not in lm_name else XMLAdapter()
    evalsetname = "testset"

    #######################
    # Obtain the benchmark, program and optimizer to execute
    #######################
    benchmark_metas, optimizers = get_benchmarks(), get_optimizers()
    benchmark_meta = benchmark_metas[bm_idx]
    program = benchmark_meta.program[program_idx]
    optimizer_config = optimizers[opt_idx][1]
    benchmark = benchmark_meta.benchmark()

    optimizer_config.langProBe_configs['launch_arbor'] = False

    if use_cache_from_opt is not None:
        assert "use_cache_from_opt" in optimizer_config.langProBe_configs
        assert optimizer_config.langProBe_configs["use_cache_from_opt"] == use_cache_from_opt

    if seed != 0:
        # Shuffle the examples
        print("Shuffling the data splits: train and val")
        train_size = len(benchmark.train_set)
        combined_train_val = benchmark.train_set + benchmark.val_set
        random.Random(seed).shuffle(combined_train_val)
        benchmark.train_set = combined_train_val[:train_size]
        benchmark.val_set = combined_train_val[train_size:]

    assert benchmark_name == (benchmark_meta.name or benchmark.__class__.__name__)
    assert num_threads <= (benchmark_meta.num_threads or os.cpu_count())
    assert prog_name == getattr(program, "_name", program.__class__.__name__)
    assert optim_name == optimizers[opt_idx][0]
    if optimizers[opt_idx][1] is not None:
        assert optimizers[opt_idx][1].name == optim_name

    if optimizer_config is not None and "run_constraints" in optimizer_config.langProBe_configs:
        run_constraints = optimizer_config.langProBe_configs["run_constraints"]
        if "benchmark_name" in run_constraints and benchmark_name not in run_constraints["benchmark_name"]:
            print(f"Skipping {benchmark_name} because it does not match the run constraints {run_constraints}")
            return

    if getattr(program, "run_constraints", None) is not None:
        run_constraints = program.run_constraints
        if "benchmark_name" in run_constraints and benchmark_name not in run_constraints["benchmark_name"]:
            print(f"Skipping {benchmark_name} because it does not match the run constraints {run_constraints}")
            return
        if "model_name" in run_constraints and lm_name not in run_constraints["model_name"]:
            print(f"Skipping {benchmark_name} because it does not match the run constraints {run_constraints}")
            return
        if "optimizer_name" in run_constraints and optim_name not in run_constraints["optimizer_name"]:
            print(f"Skipping {benchmark_name} because it does not match the run constraints {run_constraints}")
            return

    #######################
    # Check if this experiment has already executed successfully, if so, skip
    #######################
    if os.path.exists(runs_dir) and not os.path.exists(os.path.join(runs_dir, "evaluation_results")):
        # Move the existing directory to a backup location with a timestamp
        import shutil
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = f"{runs_dir}_backup_{timestamp}"
        print(f"Run directory {runs_dir} already exists. Moving to {backup_dir}...")
        try:
            os.rename(runs_dir, backup_dir)
            print(f"Fast-moved {runs_dir} to {backup_dir} via rename.")
        except OSError as e:
            shutil.move(runs_dir, backup_dir)

        directory_existed = False
    else:
        directory_existed = os.path.exists(runs_dir) and os.path.exists(os.path.join(runs_dir, "evaluation_results"))
    
    os.makedirs(runs_dir, exist_ok=True)

    print("Running", benchmark_name, prog_name, optim_name, lm_name, evalsetname, "seed", seed)

    try:
        if optimizer_config is not None and "launch_arbor" in optimizer_config.langProBe_configs and optimizer_config.langProBe_configs["launch_arbor"]:
            from gepa_artifact.utils.arbor_runner import ArborRunner
            if "GRPO" in optim_name:
                arbor_config_file_path = os.path.join(os.getcwd(), "utils/arbor/arbor_train.yaml")
                num_gpus = 3
            else:
                import torch
                num_gpus = torch.cuda.device_count()
                if num_gpus == 4:
                    arbor_config_file_path = os.path.join(os.getcwd(), "utils/arbor/arbor_inference.yaml")
                elif num_gpus == 2:
                    arbor_config_file_path = os.path.join(os.getcwd(), "utils/arbor/arbor_inference_2_gpus.yaml")
                else:
                    raise ValueError(f"Number of GPUs {num_gpus} not supported")

            arbor_config = {"config_filepath": arbor_config_file_path, "gpus": list(range(num_gpus))}

            portnum = get_free_port()
            arbor_config["portnum"] = portnum
            arbor_runner_context = ArborRunner(arbor_config["config_filepath"], arbor_config["portnum"], runs_dir)
            arbor_runner_context.__enter__()

            assert "{portnum}" in lm_config["api_base"]
            lm_config["api_base"] = lm_config["api_base"].format(portnum=arbor_config["portnum"])

        metric_counter = CounterWithLock()

        print(f"Benchmark {benchmark_name} contains {len(benchmark.train_set)} train examples, {len(benchmark.val_set)} val examples and {len(benchmark.test_set)} test examples.")

        if dry_run:
            benchmark.train_set = benchmark.train_set[:2]
            benchmark.val_set = benchmark.val_set[:2]
            if hasattr(benchmark, "dev_set"):  # no benchmark defines dev_set, so this line crashed every dry run
                benchmark.dev_set = benchmark.dev_set[:2]
            benchmark.test_set = benchmark.test_set[:2]
            print(f"Dry run: only using 2 examples from each set.")

        final_eval_set = benchmark.test_set

        with MetricWithLogger(
            metric_fn=benchmark_meta.metric,
            run_dir=runs_dir,
            counter_with_lock=metric_counter,
            train_dataset=benchmark.train_set,
            val_dataset=benchmark.val_set,
            test_dataset=benchmark.test_set,
            # log_example=True,
            log_prediction=True
        ) as metric_fn_with_logger, Logger(os.path.join(runs_dir, "run_log.txt")) as logger: # 
            # logger = Logger(os.path.join(runs_dir, "run_log.txt"))
            if optimizer_config is not None and "launch_arbor" in optimizer_config.langProBe_configs and optimizer_config.langProBe_configs["launch_arbor"]:
                logger.log("Arbor in session:", arbor_runner_context.session_name)

            #######################
            # For GEPA, if feedback_fn_maps is not provided, we create a default feedback function based on metric_with_feedback
            # and apply it to all predictors in the program.
            #######################
            if uses_gepa_setup(optim_name):

                if benchmark_meta.feedback_fn_maps is None or benchmark_meta.feedback_fn_maps[program_idx] is None:
                    def feedback_func(predictor_output, predictor_inputs, module_inputs, module_outputs, captured_trace):
                        pred = benchmark_meta.metric_with_feedback(module_inputs, module_outputs, None)
                        return {
                            "feedback_score": pred.score,
                            "feedback_text": pred.feedback,
                        }

                    feedback_fn_map = {k:feedback_func for k, v in program.named_predictors()}
                else:
                    feedback_fn_map = benchmark_meta.feedback_fn_maps[program_idx]
                    assert all(k in feedback_fn_map for k, _ in program.named_predictors())

                optimizer_config.init_args.update({
                    "named_predictor_to_feedback_fn_map": feedback_fn_map,
                    "knowledgebase_qe": None,
                    "logger": logger,
                    "run_dir": runs_dir,
                    "use_wandb": use_wandb,
                    "wandb_api_key": wandb_api_key,
                })

                logger.log("Optimizer config:", optimizer_config)

            if not os.path.exists(os.path.join(runs_dir, "config.json")):
                with open(os.path.join(runs_dir, "config.json"), "w") as f:
                    json.dump({
                        "benchmark_name": benchmark_name,
                        "program_name": prog_name,
                        "program": program,
                        "optimizer_name": optim_name,
                        "lm_name": lm_name,
                        "lm_config": lm_config,
                        "num_threads": num_threads,
                        "optimizer_config": optimizer_config,
                        "metric_lm_name": metric_lm_name,
                        "metric_lm": metric_lm,
                        **({"metric_call_cap": metric_call_cap} if metric_call_cap is not None else {}),
                        **(retriever_provenance(retriever) if retriever != "bm25" else {}),
                    }, f, default=json_encoder)

            if directory_existed:
                print(f"Run directory {runs_dir} already exists. Skipping...")
                return

            if retriever != "bm25":
                load_retriever_now(retriever, program, logger)

            eval_results = EvaluationResult(
                benchmark=benchmark_name,
                program=prog_name,
            )

            if optim_name == "Baseline" or optimizer_config is None:
                # Only run the final evaluation
                optimized_program = program
                eval_results.optimized_program = optimized_program
            else:
                # Run the optimizer, and then run the final evaluation
                optimizer = optimizer_config.optimizer
                init_args = optimizer_config.init_args
                
                #######################
                # Add various configurations to the init_args of the optimizer
                #######################
                if num_threads and "num_threads" in init_args:
                    init_args["num_threads"] = num_threads
                if "provide_logdir_in_init" in optimizer_config.langProBe_configs and optimizer_config.langProBe_configs["provide_logdir_in_init"]:
                    init_args["log_dir"] = os.path.join(runs_dir, "optimizer_logs")
                    os.makedirs(init_args["log_dir"], exist_ok=True)
                
                if "add_max_errors_to_initargs" in optimizer_config.langProBe_configs and optimizer_config.langProBe_configs["add_max_errors_to_initargs"]:
                    init_args["max_errors"] = (len(benchmark.train_set) + len(benchmark.val_set)) * 100

                if "add_max_metric_calls" in optimizer_config.langProBe_configs and optimizer_config.langProBe_configs["add_max_metric_calls"]:
                    # f"{benchmark_name}_{prog_name}_{optim_name}_{lm_name}"
                    num_mipro_invocations = get_max_invocations(benchmark_name, prog_name, metric_lm_name, opt=optimizer_config.langProBe_configs.get("max_metric_calls_source_opt_name"))
                    assert num_mipro_invocations is not None, f"Could not find max invocations for {benchmark_name}, {prog_name}, {metric_lm_name}"
                    init_args["max_metric_calls"] = num_mipro_invocations
                    if metric_call_cap is not None:
                        init_args["max_metric_calls"] = min(metric_call_cap, num_mipro_invocations)
                        logger.log(f"GEPA_MAX_METRIC_CALLS: max_metric_calls = {init_args['max_metric_calls']} (uncapped budget: {num_mipro_invocations}).")
                
                if "add_wandb_configs_to_initargs" in optimizer_config.langProBe_configs and optimizer_config.langProBe_configs["add_wandb_configs_to_initargs"]:
                    init_args["use_wandb"] = use_wandb
                    init_args["wandb_api_key"] = wandb_api_key
                    init_args["wandb_run_name"] = run_name + "_seed_" + str(seed)
                    init_args["wandb_project_name"] = "GEPA"

                if "exclude_seed_from_initargs" in optimizer_config.langProBe_configs and optimizer_config.langProBe_configs["exclude_seed_from_initargs"]:
                    init_args.pop("seed", None)
                else:
                    init_args['seed'] = seed

                compile_args = optimizer_config.compile_args
                langProBe_configs = optimizer_config.langProBe_configs | {"name": optimizer_config.name}
                optimizer = optimizer(metric=metric_fn_with_logger, **init_args)

                lm_for_optimizer = create_lm(lm_config)
                dspy.configure(lm=lm_for_optimizer, adapter=adapter)

                if "set_lm_before_optimizer" in langProBe_configs and langProBe_configs["set_lm_before_optimizer"]:
                    program.set_lm(lm_for_optimizer)
                
                print("STARTING COMPILATION FOR", benchmark_name, prog_name, optim_name, lm_name, evalsetname, "seed", seed)

                if "add_valset_to_trainset" in langProBe_configs and langProBe_configs["add_valset_to_trainset"]:
                    assert "use_valset" not in langProBe_configs or not langProBe_configs["use_valset"]
                    optimized_program = optimizer.compile(
                        program,
                        trainset = benchmark.train_set + benchmark.val_set,
                        **compile_args,
                    )
                elif "use_valset" in langProBe_configs and langProBe_configs["use_valset"]:
                    optimized_program = optimizer.compile(
                        program,
                        trainset=benchmark.train_set,
                        valset=benchmark.val_set,
                        **compile_args,
                    )
                else:
                    assert False

                if "use_model_name_from_optimized_program" in langProBe_configs and langProBe_configs["use_model_name_from_optimized_program"]:
                    lm_config["new_model_name"] = lm_for_optimizer.model
                    with open(os.path.join(runs_dir, "lm_config.json"), "w") as f:
                        json.dump(lm_config, f, default=json_encoder)

                (
                    eval_results.optimizer_cost,
                    eval_results.optimizer_input_tokens,
                    eval_results.optimizer_output_tokens,
                ) = calculate_stats(lm_for_optimizer)

                eval_results.optimizer = optim_name
                eval_results.optimized_program = optimized_program

                dspy.configure(lm=None, adapter=None)
                del lm_for_optimizer

            evaluate_prog = dspy.Evaluate(
                devset=final_eval_set,
                metric=metric_fn_with_logger,
                num_threads=num_threads,
                display_progress=True,
                max_errors=len(final_eval_set)*10,
                provide_traceback=True,
            )

            eval_lm = create_lm(lm_config)
            dspy.configure(lm=eval_lm, adapter=adapter)
            score = evaluate_prog(optimized_program)
            eval_results.score = score
            eval_results.cost, eval_results.input_tokens, eval_results.output_tokens = calculate_stats(
                eval_lm
            )

            dspy.configure(lm=None, adapter=None)
            del eval_lm

            write_evaluation_result_to_path(
                eval_results,
                os.path.join(runs_dir, "evaluation_results"),
            )
    finally:
        if optimizer_config is not None and "launch_arbor" in optimizer_config.langProBe_configs and optimizer_config.langProBe_configs["launch_arbor"]:
            arbor_runner_context.__exit__(None, None, None)

def run_experiment_and_write_results(*args, **kwargs):
    try:
        return run_experiment_and_write_results_actual(*args, **kwargs)
    except Exception as e:
        print(traceback.format_exc())
        raise e

def parse_arguments():
    parser = argparse.ArgumentParser(description='A program with boolean arguments.')
    
    # Argument 1: dry_run
    # Defaults to False. If --dry_run is passed, it becomes True.
    parser.add_argument(
        '--dry_run',
        action='store_true',
        default=False,
        help='Set to true for a dry run (default: False)'
    )

    parser.add_argument('--bm_idx', type=int, required=True, help='Index of the benchmark to run')
    parser.add_argument('--benchmark_name', type=str, required=True, help='Name of the benchmark to run')
    parser.add_argument('--num_threads', type=int, default=1, help='Number of threads to use for the benchmark (default: 1)')
    parser.add_argument('--program_idx', type=int, required=True, help='Index of the program to run')
    parser.add_argument('--prog_name', type=str, required=True, help='Name of the program to run')
    parser.add_argument('--opt_idx', type=int, required=True, help='Index of the optimizer to run')
    parser.add_argument('--optim_name', type=str, required=True, help='Name of the optimizer to run')
    parser.add_argument('--lm_config', type=json.loads, required=True, help='JSON string of the LM configuration')
    parser.add_argument('--use_cache_from_opt', type=str, default=None, help='Name of the optimizer to use cache from (default: None)')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for reproducibility (default: 0)')

    args = parser.parse_args()

    if 'api_key' in args.lm_config and args.lm_config['api_key'].startswith('env:'):
        # If the API key is specified as an environment variable, we will set it here
        env_var = args.lm_config['api_key'].split(':')[1]
        if env_var in os.environ:
            args.lm_config['api_key'] = os.environ[env_var]
        else:
            raise ValueError(f"Environment variable {env_var} not found. Please set it before running the script. It is required for the LM configuration.")

    return args

if __name__ == "__main__":
    assert "OPENAI_API_KEY" in os.environ, "Please set the OPENAI_API_KEY environment variable."
    # wandb logging can be switched off with GEPA_USE_WANDB=0 (or false/no/off), useful for offline runs
    use_wandb = os.environ.get("GEPA_USE_WANDB", "1").strip().lower() not in ("0", "false", "no", "off")
    if use_wandb:
        assert "WANDB_API_KEY" in os.environ, "Please set the WANDB_API_KEY environment variable."
    openai_api_key = os.environ["OPENAI_API_KEY"]
    wandb_api_key = os.environ.get("WANDB_API_KEY")
    args = parse_arguments()
    run_experiment_and_write_results(
        **args.__dict__,
    )
