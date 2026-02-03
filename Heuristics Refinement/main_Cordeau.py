import os
import glob
import pickle
import ast
import time
import json
import math
import random
import numpy as np
import pandas as pd
from copy import deepcopy
from typing import List, Dict, Tuple, Any
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from Heuristics import *
from Utils import *

data_directory = "Datasets/Cordeau_Pickles/"
solution_dir = "Initial Solutions"
Dataset = 'Cordeau'  # only Cordeau supported in this run script

# -----------------------
# Load initial solution CSV and dataset files
# expecting Model_Cordeau_Results.csv with columns ['Key','Initial Solution']
# and dataset directory with pickled per-instance objects
# -----------------------
solution_files = {'Cordeau':'Model_Cordeau_Results.csv'}
data_directories = {'Cordeau':'Cordeau'}  # subdir under directory

loaded_pds = {}
for key in list(solution_files.keys()):
    csv_path = os.path.join(solution_dir, solution_files[key])
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Initial solution file not found: {csv_path}")
    loaded_pds[key] = pd.read_csv(csv_path, usecols=['Key', 'Initial Solution'])

dataset_paths = {}
for key in list(data_directories.keys()):
    dataset_paths[key] = sorted(glob.glob(f'{data_directory}/*'))

loaded_data = {}
for key in list(dataset_paths.keys()):
    # load all pickles in that directory 
    loaded_data[key] = [read_from_pickle(dataset_paths[key][i]) for i in range(len(dataset_paths[key]))]

print(f"Loaded dataset keys: {list(loaded_data.keys())}")
print(f"Instances found for {Dataset}: {len(loaded_data[Dataset])}")


# wrapper mapping names to functions (these will be used by experiment harness)
HEURISTIC_WRAPPERS = {
    "BestImp-2Opt": lambda inst, depot, routes, **kw: best_improvement_2opt_routes(inst, depot, routes, **kw),
    "FirstImp-2Opt": lambda inst, depot, routes, **kw: first_improvement_routes(inst, depot, routes, op='2opt', **kw),
    "FirstImp-Relocate": lambda inst, depot, routes, **kw: first_improvement_routes(inst, depot, routes, op='relocate', **kw),
    "GreedyRelocate": lambda inst, depot, routes, **kw: greedy_relocate_routes(inst, depot, routes, **kw),
    "GreedySwap": lambda inst, depot, routes, **kw: greedy_swap_routes(inst, depot, routes, **kw),
    "Shuffled2OptHC": lambda inst, depot, routes, **kw: shuffled_2opt_routes(inst, depot, routes, **kw),
#    "LimitedILS": lambda inst, depot, routes, **kw: limited_ils_routes(inst, depot, routes, **kw),
    "SimulatedAnnealing": lambda inst, depot, routes, **kw: simulated_annealing_routes(inst, depot, routes, **kw),
    "Tabu": lambda inst, depot, routes, **kw: tabu_search_routes(inst, depot, routes, **kw),
    "RCLInsertion": lambda inst, depot, routes, **kw: rcl_insertion_routes(inst, depot, routes, **kw),
    "GRASP": lambda inst, depot, routes, **kw: grasp_routes(inst, depot, routes, **kw),
}



import traceback
from threading import Lock

RESULTS_DIR = os.path.join("", "results")
TMP_DIR = os.path.join(RESULTS_DIR, "tmp")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

CSV_PATH = os.path.join(RESULTS_DIR, f"vrp_experiment_results_{Dataset}.csv")

# CSV columns requested
CSV_COLUMNS = [
    "dataset", "instance_id", "depot_id", "mode", "algorithm", "seed",
    "time_budget_checkpoint_s", "initial_solution", "initial_distance",
    "final_solution", "final_distance", "cost", "time_penalty", "run_time_s"
]


# helper: write header if CSV doesn't exist
if not os.path.exists(CSV_PATH):
    pd.DataFrame(columns=CSV_COLUMNS).to_csv(CSV_PATH, index=False)

# -----------------------
# Helper: checkpoint callback factory
# Will append checkpoint rows to CSV as they occur
# -----------------------
from threading import Lock
csv_lock = Lock()


# -----------------------
# New: worker-local logging → write JSON-lines (one JSON object per line)
# Each worker writes to its own jsonl file identified by instance,depot,alg,seed,mode.
# -----------------------
def _make_task_jsonl_path(instance_id, depot_id, algorithm, seed, mode):
    safe_alg = str(algorithm).replace("/", "_").replace(" ", "_")
    fname = f"inst{instance_id}_depot{depot_id}_alg{safe_alg}_seed{seed}_{mode}.jsonl"
    return os.path.join(TMP_DIR, fname)


def make_checkpoint_callback(instance_id, depot_id, mode, algorithm, seed, init_routes, init_dist, gamma, delta, alpha, beta):
    """
    Return callback that appends checkpoint rows as JSON lines to a per-task file.
    This is safe for parallel execution because each worker has a distinct file.
    """
    task_file = _make_task_jsonl_path(instance_id, depot_id, algorithm, seed, mode)
    # ensure file exists (create)
    open(task_file, "a").close()

    def checkpoint_callback(check_s, routes, cost_val, elapsed):
        try:
            final_seq = build_depot_sequence_from_routes(routes, depot_id)
            # compute dist & timepen
            dist = float(sum([instance_local.route_distance(depot_id, [depot_id] + r + [depot_id]) for r in routes]))
            tp = float(sum([instance_local.route_time_penalty(depot_id, [depot_id] + r + [depot_id], alpha, beta) for r in routes]))
            cost = float(gamma * dist + delta * tp)
            row = {
                "dataset": Dataset,
                "instance_id": instance_id,
                "depot_id": depot_id,
                "mode": mode,
                "algorithm": algorithm,
                "seed": seed,
                "time_budget_checkpoint_s": int(check_s),
                "initial_solution": json.dumps(init_routes),
                "initial_distance": float(init_dist),
                "final_solution": json.dumps(final_seq),
                "final_distance": float(dist),
                "cost": float(cost),
                "time_penalty": float(tp),
                "run_time_s": float(elapsed)
            }
            # append JSON line
            with open(task_file, "a") as f:
                f.write(json.dumps(row) + "\n")
            # optional quick log
            print(f"[worker-write] task {os.path.basename(task_file)} cp={check_s}s cost={cost:.3f}")
        except Exception as e:
            print("Error in checkpoint_callback (worker):", e)
            traceback.print_exc()
    return checkpoint_callback

# -----------------------
# Per-depot worker: run given heuristic on a depot, checkpointed.
# Accepts: instance_local (VRPInstance), depot_id, init_seq (list sequence from initial_solution),
# algorithm name (string key of HEURISTIC_WRAPPERS), seed, mode ('sequential' or 'parallel'), max_budget
# -----------------------
# -----------------------
# depot_worker now writes only to its own jsonl file (via callback); returns path to jsonl file for merging.
# -----------------------
def depot_worker(instance_local_obj, instance_id, depot_id, init_seq, algorithm, seed, mode, max_budget_s, gamma, delta, alpha, beta):
    """
    Runs heuristic on one depot. Writes checkpoint lines to a per-task jsonl file.
    Returns the task_file path (so main can merge later).
    """
    # prepare initial routes (list of customer-only routes)
    init_routes = parse_depot_sequence(init_seq, depot_id)  # returns customer-only routes
    # compute initial distance/timepen/cost
    dist_init = 0.0
    tp_init = 0.0
    for r in init_routes:
        tour = [depot_id] + r + [depot_id]
        dist_init += instance_local_obj.route_distance(depot_id, tour)
        tp_init += instance_local_obj.route_time_penalty(depot_id, tour, alpha, beta)
    cost_init = gamma * dist_init + delta * tp_init

    # define checkpoint callback that writes to a per-task jsonl file
    cp_cb = make_checkpoint_callback(instance_id, depot_id, mode, algorithm, seed, init_routes, dist_init, gamma, delta, alpha, beta)

    # actual heuristic function (per-route signature in HEURISTIC_WRAPPERS expects instance, depot, routes)
    heuristic_fn = HEURISTIC_WRAPPERS.get(algorithm, None)
    if heuristic_fn is None:
        raise ValueError(f"Unknown heuristic {algorithm}")

    # run heuristic with time budget and callback (the heuristics respect max_time and call checkpoint)
    t0 = time.time()
    try:
        new_routes = heuristic_fn(instance_local_obj, depot_id, deepcopy(init_routes),
                                  gamma=gamma, delta=delta, alpha=alpha, beta=beta,
                                  max_time=max_budget_s, checkpoint_callback=cp_cb)
    except TypeError:
        new_routes = heuristic_fn(instance_local_obj, depot_id, deepcopy(init_routes))

    elapsed = time.time() - t0

    # compute final metrics and append final checkpoint line to the same jsonl
    final_seq = build_depot_sequence_from_routes(new_routes, depot_id)
    dist_final = 0.0
    tp_final = 0.0
    for r in new_routes:
        tour = [depot_id] + r + [depot_id]
        dist_final += instance_local_obj.route_distance(depot_id, tour)
        tp_final += instance_local_obj.route_time_penalty(depot_id, tour, alpha, beta)
    cost_final = gamma * dist_final + delta * tp_final

    # write final row into the same task file (so all checkpoints + final are together)
    task_file = _make_task_jsonl_path(instance_id, depot_id, algorithm, seed, mode)
    final_row = {
        "dataset": Dataset,
        "instance_id": instance_id,
        "depot_id": depot_id,
        "mode": mode,
        "algorithm": algorithm,
        "seed": seed,
        "time_budget_checkpoint_s": int(max_budget_s),
        "initial_solution": json.dumps(init_routes),
        "initial_distance": float(dist_init),
        "final_solution": json.dumps(final_seq),
        "final_distance": float(dist_final),
        "cost": float(cost_final),
        "time_penalty": float(tp_final),
        "run_time_s": float(elapsed)
    }
    with open(task_file, "a") as f:
        f.write(json.dumps(final_row) + "\n")

    # return the task file path so the main process can merge later
    return task_file

# -----------------------
# Helper: merge all jsonl files into CSV (main process)
# Reads jsonl files listed in `task_files`, appends to CSV and deduplicates.
# -----------------------
def merge_jsonl_to_csv(task_files, csv_path=CSV_PATH):
    if not task_files:
        return 0
    # load existing CSV
    if os.path.exists(csv_path):
        df_existing = pd.read_csv(csv_path)
    else:
        df_existing = pd.DataFrame(columns=CSV_COLUMNS)

    # load new rows
    rows = []
    for tf in task_files:
        try:
            with open(tf, "r") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
        except Exception as e:
            print(f"Warning: failed to read task file {tf}: {e}")
    if not rows:
        return 0
    df_new = pd.DataFrame(rows)

    # combine and deduplicate on natural key:
    key_cols = ["dataset", "instance_id", "depot_id", "mode", "algorithm", "seed", "time_budget_checkpoint_s"]
    df_combined = pd.concat([df_existing, df_new], ignore_index=True, sort=False)
    # drop duplicates keeping the last occurrence (so newly produced rows replace older ones)
    df_combined.drop_duplicates(subset=key_cols, keep="last", inplace=True)
    # reorder columns to CSV_COLUMNS if possible
    for c in CSV_COLUMNS:
        if c not in df_combined.columns:
            df_combined[c] = None
    df_combined = df_combined[CSV_COLUMNS]

    # atomic write: write to tmp then rename
    tmp_csv = csv_path + ".tmp"
    df_combined.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, csv_path)

    # remove processed task files
    for tf in task_files:
        try:
            os.remove(tf)
        except Exception:
            pass

    return len(df_new)

# -----------------------
# run_parallel_instance now collects task files and merges at the end.
# -----------------------
def run_parallel_instance(instance_local_obj, instance_id, initial_solution, algorithms, seed, max_budget_s, gamma, delta, alpha, beta, max_workers=24):
    out_task_files = []
    depots = sorted(list(initial_solution.keys()))
    tasks = []
    # Build tasks: for every depot and algorithm, run independent job
    for depot_id in depots:
        for alg in algorithms:
            tasks.append((instance_local_obj, instance_id, depot_id, initial_solution[depot_id], alg, seed, "parallel", max_budget_s, gamma, delta, alpha, beta))

    print(f"[PARALLEL] Launching {len(tasks)} tasks with up to {min(max_workers, len(tasks))} workers.")
    # run in process pool
    with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as exe:
        future_to_task = {exe.submit(depot_worker, *task): task for task in tasks}
        for fut in as_completed(future_to_task):
            task = future_to_task[fut]
            try:
                task_file = fut.result()  # this returns the path to the per-task jsonl file
                out_task_files.append(task_file)
                print(f"[PARALLEL] Completed inst {task[1]} depot {task[2]} alg {task[4]} seed {task[5]} -> wrote {os.path.basename(task_file)}")
            except Exception as e:
                print(f"Error in parallel task {task}: {e}")
                traceback.print_exc()

    # After all tasks complete, merge new jsonl files into the master CSV (single-threaded, safe)
    num_new = merge_jsonl_to_csv(out_task_files, csv_path=CSV_PATH)
    print(f"[PARALLEL] Merged {num_new} new rows into {CSV_PATH} from {len(out_task_files)} task files.")
    return out_task_files

# -----------------------
# run_sequential_instance: we can implement it to also write per-task jsonl files and then merge immediately.
# This keeps behavior consistent and makes resume/repeat logic simpler.
# -----------------------
def run_sequential_instance(instance_local_obj, instance_id, initial_solution, algorithms, seed, max_budget_s, gamma, delta, alpha, beta):
    task_files = []
    depots = sorted(list(initial_solution.keys()))
    for depot_id in depots:
        for alg in algorithms:
            try:
                print(f"[SEQUENTIAL] inst {instance_id} depot {depot_id} alg {alg} seed {seed}")
                task_file = depot_worker(instance_local_obj, instance_id, depot_id, initial_solution[depot_id], alg, seed, "sequential", max_budget_s, gamma, delta, alpha, beta)
                task_files.append(task_file)
            except Exception as e:
                print(f"Error in sequential depot {depot_id} alg {alg}: {e}")
                traceback.print_exc()
    # merge all sequential task files into CSV
    merged = merge_jsonl_to_csv(task_files, csv_path=CSV_PATH)
    print(f"[SEQUENTIAL] Merged {merged} rows into CSV for instance {instance_id} seed {seed}")
    return merged


instance_local = None

def main_experiments():
    global instance_local
    # algorithm selection - include all heuristics
    algorithms = list(HEURISTIC_WRAPPERS.keys())  # all algorithms
    print("Algorithms to evaluate:", algorithms)

    # seeds
    seeds = [1001, 1002, 1003, 1004, 1005]

    # parameters
    GAMMA = 1.0
    DELTA = 1.0
    ALPHA = 0.1
    BETA  = 0.2

    # find three instance indices to use
    instance_indices = [0, 2, 4] ## aound 50 and 200 in Cordeau dataset 
    print("Selected instance indices:", instance_indices)
    if not instance_indices:
        # fallback: use first three
        instance_indices = [0,1,2]

    for inst_idx in instance_indices:
        print("==== Running experiments for instance index:", inst_idx, "====")
        # reconstruct instance objects
        validation_dataset = loaded_data[Dataset][inst_idx]
        # here we'll assume validation_dataset is a tuple-like or dict-like object
        try:
            if isinstance(validation_dataset, dict):
                depots = validation_dataset.get('depots')
                customers = validation_dataset.get('customers')
                demand = validation_dataset.get('demand')
                time_windows = validation_dataset.get('time_windows', {})
                service_times = validation_dataset.get('service_times', {})
            else:
                # assume tuple-like
                try:
                    depots, customers, demand, time_windows, service_times = validation_dataset
                    depots = depots[0]
                    customers = customers[0]
                    demand = demand[0]
                    time_windows = time_windows[0]
                    service_times = service_times[0]
                    
                    print(depots.shape, customers.shape, demand.shape, time_windows.shape, service_times.shape)
                    
                except Exception:
                    # fallback: try indexing
                    depots = validation_dataset[0]
                    customers = validation_dataset[1]
                    demand = validation_dataset[2]
                    time_windows = validation_dataset[3] if len(validation_dataset) > 3 else {}
                    service_times = validation_dataset[4] if len(validation_dataset) > 4 else {}
        except Exception as e:
            print("Error unpacking validation_dataset:", e)
            depots, customers, demand, time_windows, service_times = [], [], {}, {}, {}

        # Build coordinates dictionaries 
        total_coords = {}
        C = {}
        D = {}
        time_windows_customers = {}
        service_times_customers = {}
        Demands = {}
        index = 0
        # depots assumed as list of (x,y)
        if hasattr(depots, '__len__'):
            for item in range(len(depots)):
                total_coords[index] = (float(depots[item][0]), float(depots[item][1]))
                D[index] = total_coords[index]
                index += 1
        # customers assumed similar
        if hasattr(customers, '__len__'):
            for item in range(len(customers)):
                total_coords[index] = (float(customers[item][0]), float(customers[item][1]))
                C[index] = total_coords[index]
                # time_windows and service_times may be lists or dicts keyed by position; adapt
                if isinstance(time_windows, dict):
                    time_windows_customers[index] = tuple(time_windows.get(item, (0.0, 1e9)))
                elif hasattr(time_windows, '__len__') and item < len(time_windows):
                    time_windows_customers[index] = tuple(time_windows[item])
                else:
                    time_windows_customers[index] = (0.0, 1e9)
                if isinstance(service_times, dict):
                    service_times_customers[index] = float(service_times.get(item, 0.0))
                elif hasattr(service_times, '__len__') and item < len(service_times):
                    service_times_customers[index] = float(service_times[item])
                else:
                    service_times_customers[index] = 0.0
                if isinstance(demand, dict):
                    Demands[index] = demand.get(item, 0)
                elif hasattr(demand, '__len__') and item < len(demand):
                    Demands[index] = demand[item]
                index += 1

        # compute distance matrix
        distance_matrix = compute_distances(total_coords)
        # instantiate VRPInstance
        instance_local = VRPInstance(distance_matrix, time_windows=time_windows_customers, service_times=service_times_customers)

        # load initial solution
        initial_solution_raw = loaded_pds[Dataset]['Initial Solution'][inst_idx]
        initial_solution = ast.literal_eval(initial_solution_raw)
        print("Initial solution loaded for instance", inst_idx)

        # compute initial metrics per depot
        init_dist, init_timepen = compute_total_distance_and_timepenalty(instance_local, initial_solution, alpha=ALPHA, beta=BETA)
        init_cost = GAMMA * init_dist + DELTA * init_timepen
        print(f"Initial: dist={init_dist:.3f} timepen={init_timepen:.3f} cost={init_cost:.3f}")

        # Run experiments for 5 seeds
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            # SEQUENTIAL mode
            print(f"--- SEQUENTIAL runs for instance {inst_idx}, seed {seed} ---")
            run_sequential_instance(instance_local, inst_idx, initial_solution, algorithms, seed, max_budget_s=1800, gamma=GAMMA, delta=DELTA, alpha=ALPHA, beta=BETA)
            # PARALLEL mode
            print(f"--- PARALLEL runs for instance {inst_idx}, seed {seed} ---")
            run_parallel_instance(instance_local, inst_idx, initial_solution, algorithms, seed, max_budget_s=1800, gamma=GAMMA, delta=DELTA, alpha=ALPHA, beta=BETA, max_workers=24)
        print(f"==== Finished instance {inst_idx} ====")

if __name__ == "__main__":
    main_experiments()


