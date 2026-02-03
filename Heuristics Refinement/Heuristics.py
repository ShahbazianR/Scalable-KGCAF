import os
import re
from tqdm import tqdm
import glob
import numpy as np
import ast
import math

from copy import deepcopy
import math
import random
import heapq
from typing import List, Tuple, Optional
from Utils import *

import threading

# Checkpoints times (seconds)
CHECKPOINT_SECONDS = [60, 300, 900, 1200, 1800]  # 1,5,15,20,30 minutes

# ---------- Basic route-level move utilities (copied) ----------
def apply_2opt_on_route(route: List[int], i: int, j: int) -> List[int]:
    new_route = route[:i] + route[i:j+1][::-1] + route[j+1:]
    return new_route

def swap_in_routes(routes: List[List[int]], r1_idx: int, i: int, r2_idx: int, j: int) -> List[List[int]]:
    sol = deepcopy(routes)
    sol[r1_idx] = sol[r1_idx][:]
    sol[r2_idx] = sol[r2_idx][:]
    sol[r1_idx][i], sol[r2_idx][j] = sol[r2_idx][j], sol[r1_idx][i]
    return sol

def relocate_in_routes(routes: List[List[int]], from_r: int, pos: int, to_r: int, to_pos: int) -> List[List[int]]:
    sol = deepcopy(routes)
    customer = sol[from_r].pop(pos)
    sol[to_r].insert(to_pos, customer)
    return sol

def remove_customers_from_routes(routes: List[List[int]], customers: List[Tuple[int,int]]) -> Tuple[List[List[int]], List[int]]:
    sol = deepcopy(routes)
    removed = []
    grouped = {}
    for r, p in customers:
        grouped.setdefault(r, []).append(p)
    for r, positions in grouped.items():
        for p in sorted(positions, reverse=True):
            removed.append(sol[r].pop(p))
    return sol, removed

def insert_customer_at_routes(routes: List[List[int]], node: int, r_idx: int, pos: int) -> List[List[int]]:
    sol = deepcopy(routes)
    sol[r_idx].insert(pos, node)
    return sol


# Each function now accepts max_time (seconds) and checkpoint_callback(optional)
def best_improvement_2opt_routes(instance: VRPInstance, depot: int, routes: List[List[int]],
                                 gamma=1.0, delta=1.0, alpha=0.1, beta=0.2,
                                 max_time=1800, checkpoint_callback=None):
    sol = deepcopy(routes)
    sol = [route[:] for route in sol]
    start_time = time.time()
    improved = True
    it = 0
    next_cp_idx = 0
    best_cost_overall = sum(instance.route_cost(depot, [depot] + r + [depot], gamma, delta, alpha, beta) for r in sol)
    while improved and (time.time() - start_time) < max_time:
        improved = False
        it += 1
        for r_idx, route in enumerate(sol):
            L = len(route)
            if L < 2:
                continue
            base_cost = instance.route_cost(depot, [depot] + route + [depot], gamma, delta, alpha, beta)
            best_gain = 0.0
            best_i = best_j = None
            for i in range(0, L-1):
                for j in range(i+1, L):
                    new_route = apply_2opt_on_route(route, i, j)
                    new_cost = instance.route_cost(depot, [depot] + new_route + [depot], gamma, delta, alpha, beta)
                    gain = base_cost - new_cost
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_i, best_j = i, j
            if best_gain > 1e-12:
                sol[r_idx] = apply_2opt_on_route(route, best_i, best_j)
                improved = True
        # checkpoint
        elapsed = time.time() - start_time
        total_cost = sum(instance.route_cost(depot, [depot] + r + [depot], gamma, delta, alpha, beta) for r in sol)
        if checkpoint_callback:
            while next_cp_idx < len(CHECKPOINT_SECONDS) and elapsed >= CHECKPOINT_SECONDS[next_cp_idx]:
                checkpoint_callback(CHECKPOINT_SECONDS[next_cp_idx], deepcopy(sol), total_cost, elapsed)
                next_cp_idx += 1
    return sol

def first_improvement_routes(instance: VRPInstance, depot: int, routes: List[List[int]], op: str,
                             gamma=1.0, delta=1.0, alpha=1.0, beta=1.0,
                             max_time=1800, checkpoint_callback=None, max_no_improve=200):
    start_time = time.time()
    sol = deepcopy(routes)
    current_cost = sum(instance.route_cost(depot, [depot] + r + [depot], gamma, delta, alpha, beta) for r in sol)
    no_improve = 0
    next_cp_idx = 0
    while no_improve < max_no_improve and (time.time()-start_time) < max_time:
        moved = False
        if op == '2opt':
            for r_idx, route in enumerate(sol):
                L = len(route)
                for i in range(0, L-1):
                    for j in range(i+1, L):
                        new_route = apply_2opt_on_route(route, i, j)
                        new_sol = deepcopy(sol)
                        new_sol[r_idx] = new_route
                        new_cost = sum(instance.route_cost(depot, [depot]+rr+[depot], gamma, delta, alpha, beta)
                                       for rr in new_sol)
                        if new_cost < current_cost - 1e-12:
                            sol = new_sol
                            current_cost = new_cost
                            moved = True
                            break
                    if moved: break
                if moved: break
        elif op == 'swap':
            R = len(sol)
            for r1 in range(R):
                for i in range(len(sol[r1])):
                    for r2 in range(r1, R):
                        start_j = i+1 if r1==r2 else 0
                        for j in range(start_j, len(sol[r2])):
                            new_sol = swap_in_routes(sol, r1, i, r2, j)
                            new_cost = sum(instance.route_cost(depot, [depot]+rr+[depot], gamma, delta, alpha, beta)
                                           for rr in new_sol)
                            if new_cost < current_cost - 1e-12:
                                sol = new_sol
                                current_cost = new_cost
                                moved = True
                                break
                        if moved: break
                    if moved: break
                if moved: break
        elif op == 'relocate':
            R = len(sol)
            for r1 in range(R):
                for i in range(len(sol[r1])):
                    for r2 in range(R):
                        for pos in range(len(sol[r2])+1):
                            if r1==r2 and (pos==i or pos==i+1):
                                continue
                            new_sol = relocate_in_routes(sol, r1, i, r2, pos)
                            new_cost = sum(instance.route_cost(depot, [depot]+rr+[depot], gamma, delta, alpha, beta)
                                           for rr in new_sol)
                            if new_cost < current_cost - 1e-12:
                                sol = new_sol
                                current_cost = new_cost
                                moved = True
                                break
                        if moved: break
                    if moved: break
                if moved: break
        else:
            raise ValueError("Unsupported operation")
        if not moved:
            no_improve += 1
        else:
            no_improve = 0

        elapsed = time.time() - start_time
        if checkpoint_callback:
            while next_cp_idx < len(CHECKPOINT_SECONDS) and elapsed >= CHECKPOINT_SECONDS[next_cp_idx]:
                checkpoint_callback(CHECKPOINT_SECONDS[next_cp_idx], deepcopy(sol), current_cost, elapsed)
                next_cp_idx += 1

    return sol

def greedy_relocate_routes(instance: VRPInstance, depot: int, routes: List[List[int]],
                           gamma, delta, alpha, beta, max_time=1800, checkpoint_callback=None):
    start_time = time.time()
    sol = deepcopy(routes)
    next_cp_idx = 0
    while True and (time.time()-start_time) < max_time:
        best_gain = 0.0
        best_move = None
        base_cost = sum(instance.route_cost(depot, [depot] + r + [depot], gamma, delta, alpha, beta) for r in sol)
        R = len(sol)
        for r1 in range(R):
            for i in range(len(sol[r1])):
                for r2 in range(R):
                    for pos in range(len(sol[r2])+1):
                        if r1 == r2 and (pos == i or pos == i+1):
                            continue
                        new_sol = relocate_in_routes(sol, r1, i, r2, pos)
                        new_cost = sum(instance.route_cost(depot, [depot] + rr + [depot], gamma, delta, alpha, beta) for rr in new_sol)
                        gain = base_cost - new_cost
                        if gain > best_gain + 1e-12:
                            best_gain = gain
                            best_move = (r1, i, r2, pos)
        if best_move is None:
            break
        sol = relocate_in_routes(sol, *best_move)
        elapsed = time.time() - start_time
        if checkpoint_callback:
            while next_cp_idx < len(CHECKPOINT_SECONDS) and elapsed >= CHECKPOINT_SECONDS[next_cp_idx]:
                total_cost = sum(instance.route_cost(depot, [depot] + r + [depot], gamma, delta, alpha, beta) for r in sol)
                checkpoint_callback(CHECKPOINT_SECONDS[next_cp_idx], deepcopy(sol), total_cost, elapsed)
                next_cp_idx += 1
    return sol

def greedy_swap_routes(instance: VRPInstance, depot: int, routes: List[List[int]],
                       gamma, delta, alpha, beta, max_time=1800, checkpoint_callback=None):
    start_time = time.time()
    sol = deepcopy(routes)
    next_cp_idx = 0
    while True and (time.time()-start_time) < max_time:
        best_gain = 0.0
        best_move = None
        base_cost = sum(instance.route_cost(depot, [depot] + r + [depot], gamma, delta, alpha, beta) for r in sol)
        R = len(sol)
        for r1 in range(R):
            for i in range(len(sol[r1])):
                for r2 in range(r1, R):
                    start_j = i+1 if r1==r2 else 0
                    for j in range(start_j, len(sol[r2])):
                        new_sol = swap_in_routes(sol, r1, i, r2, j)
                        new_cost = sum(instance.route_cost(depot, [depot] + rr + [depot], gamma, delta, alpha, beta) for rr in new_sol)
                        gain = base_cost - new_cost
                        if gain > best_gain + 1e-12:
                            best_gain = gain
                            best_move = (r1, i, r2, j)
        if best_move is None:
            break
        sol = swap_in_routes(sol, *best_move)
        elapsed = time.time() - start_time
        if checkpoint_callback:
            while next_cp_idx < len(CHECKPOINT_SECONDS) and elapsed >= CHECKPOINT_SECONDS[next_cp_idx]:
                total_cost = sum(instance.route_cost(depot, [depot] + r + [depot], gamma, delta, alpha, beta) for r in sol)
                checkpoint_callback(CHECKPOINT_SECONDS[next_cp_idx], deepcopy(sol), total_cost, elapsed)
                next_cp_idx += 1
    return sol

def shuffled_2opt_routes(instance: VRPInstance, depot: int, routes: List[List[int]], shuffle_count=3,
                         gamma=1.0, delta=1.0, alpha=1.0, beta=1.0, max_rounds=50, max_time=1800, checkpoint_callback=None):
    start_time = time.time()
    sol = deepcopy(routes)
    rounds = 0
    improved = True
    next_cp_idx = 0
    while improved and rounds < max_rounds and (time.time()-start_time) < max_time:
        rounds += 1
        improved = False
        s_prime = deepcopy(sol)
        for _ in range(shuffle_count):
            if not s_prime:
                continue
            r_idx = random.randrange(len(s_prime))
            L = len(s_prime[r_idx])
            if L < 2:
                continue
            i = random.randrange(0, L-1)
            j = random.randrange(i+1, L)
            s_prime[r_idx] = apply_2opt_on_route(s_prime[r_idx], i, j)
        s_double = first_improvement_routes(instance, depot, s_prime, op='2opt', gamma=gamma, delta=delta, alpha=alpha, beta=beta, max_time=max_time)
        cost_sol = sum(instance.route_cost(depot, [depot] + rr + [depot], gamma, delta, alpha, beta) for rr in sol)
        cost_s_double = sum(instance.route_cost(depot, [depot] + rr + [depot], gamma, delta, alpha, beta) for rr in s_double)
        if cost_s_double < cost_sol - 1e-12:
            sol = s_double
            improved = True
        elapsed = time.time() - start_time
        if checkpoint_callback:
            while next_cp_idx < len(CHECKPOINT_SECONDS) and elapsed >= CHECKPOINT_SECONDS[next_cp_idx]:
                total_cost = sum(instance.route_cost(depot, [depot] + r + [depot], gamma, delta, alpha, beta) for r in sol)
                checkpoint_callback(CHECKPOINT_SECONDS[next_cp_idx], deepcopy(sol), total_cost, elapsed)
                next_cp_idx += 1
    return sol

def limited_ils_routes(instance: VRPInstance, depot: int, routes: List[List[int]],
                       perturb_count=2, max_iterations=200,
                       gamma=1.0, delta=1.0, alpha=1.0, beta=1.0,
                       max_time=1800, checkpoint_callback=None):
    start_time = time.time()
    best = deepcopy(routes)
    best_cost = sum(instance.route_cost(depot, r, gamma, delta, alpha, beta) for r in best)
    best = [route[:] for route in best]
    it = 0
    next_cp_idx = 0
    while it < max_iterations and (time.time()-start_time) < max_time:
        it += 1
        s_prime = deepcopy(best)
        non_empty_routes = [i for i, r in enumerate(s_prime) if len(r) > 0]
        if len(non_empty_routes) < 1:
            continue
        for _ in range(perturb_count):
            from_r = random.choice(non_empty_routes)
            pos = random.randrange(len(s_prime[from_r]))
            to_r = random.randrange(len(s_prime))
            to_pos = random.randrange(len(s_prime[to_r]) + 1)
            if from_r == to_r:
                continue
            s_prime = relocate_in_routes(s_prime, from_r, pos, to_r, to_pos)
        s_double = first_improvement_routes(instance, depot, s_prime, op='relocate',
                                            gamma=gamma, delta=delta, alpha=alpha, beta=beta, max_time=max_time)
        s_double = first_improvement_routes(instance, depot, s_double, op='swap',
                                            gamma=gamma, delta=delta, alpha=alpha, beta=beta, max_time=max_time)
        cost = sum(instance.route_cost(depot, [depot]+r+[depot], gamma, delta, alpha, beta) for r in s_double)
        if cost < best_cost - 1e-12:
            best = s_double
            best_cost = cost
        elapsed = time.time() - start_time
        if checkpoint_callback:
            while next_cp_idx < len(CHECKPOINT_SECONDS) and elapsed >= CHECKPOINT_SECONDS[next_cp_idx]:
                checkpoint_callback(CHECKPOINT_SECONDS[next_cp_idx], deepcopy(best), best_cost, elapsed)
                next_cp_idx += 1
    return best

def simulated_annealing_routes(instance: VRPInstance, depot: int, routes: List[List[int]],
                               T_init=1.0, cooling_rate=0.995, gamma=1.0, delta=1.0, alpha=1.0, beta=1.0,
                               max_iter=5000, max_time=1800, checkpoint_callback=None):
    start_time = time.time()
    sol = deepcopy(routes)
    best = deepcopy(routes)
    current_cost = sum(instance.route_cost(depot, [depot] + r + [depot], gamma, delta, alpha, beta) for r in sol)
    best_cost = current_cost
    T = T_init
    it = 0
    next_cp_idx = 0
    while it < max_iter and T > 1e-6 and (time.time()-start_time) < max_time:
        it += 1
        r_idx = random.randrange(len(sol)) if len(sol) > 0 else 0
        route = sol[r_idx] if len(sol) > 0 else []
        if len(route) < 2:
            T *= cooling_rate
            continue
        i, j = sorted(random.sample(range(len(route)), 2))
        new_route = route[:i] + route[i:j+1][::-1] + route[j+1:]
        new_sol = deepcopy(sol)
        new_sol[r_idx] = new_route
        new_cost = sum(instance.route_cost(depot, [depot] + r + [depot], gamma, delta, alpha, beta) for r in new_sol)
        delta_cost = new_cost - current_cost
        if delta_cost < 0 or random.random() < math.exp(-delta_cost / T):
            sol = new_sol
            current_cost = new_cost
            if current_cost < best_cost - 1e-12:
                best = deepcopy(sol)
                best_cost = current_cost
        T *= cooling_rate
        elapsed = time.time() - start_time
        if checkpoint_callback:
            while next_cp_idx < len(CHECKPOINT_SECONDS) and elapsed >= CHECKPOINT_SECONDS[next_cp_idx]:
                checkpoint_callback(CHECKPOINT_SECONDS[next_cp_idx], deepcopy(best), best_cost, elapsed)
                next_cp_idx += 1
    return best

def tabu_search_routes(instance: VRPInstance, depot: int, routes: List[List[int]],
                       tenure=None, max_iterations=200,
                       gamma=1.0, delta=1.0, alpha=1.0, beta=1.0,
                       max_time=1800, checkpoint_callback=None):
    n_customers = sum(len(r) for r in routes)
    if tenure is None:
        tenure = max(5, int(math.sqrt(max(1, n_customers))))
    start_time = time.time()
    sol = [r[:] for r in deepcopy(routes)]
    best = deepcopy(sol)
    best_cost = sum(instance.route_cost(depot, [depot]+r+[depot], gamma, delta, alpha, beta) for r in best)
    current_cost = best_cost
    tabu_queue = []
    tabu_set = set()
    iteration = 0
    next_cp_idx = 0
    while iteration < max_iterations and (time.time()-start_time) < max_time:
        iteration += 1
        best_neighbor = None
        best_neighbor_cost = float('inf')
        best_move = None
        R = len(sol)
        # Relocate
        for r1 in range(R):
            for i in range(len(sol[r1])):
                for r2 in range(R):
                    for pos in range(len(sol[r2])+1):
                        if r1 == r2 and (pos == i or pos == i+1):
                            continue
                        move_id = ('relocate', r1, i, r2, pos)
                        if move_id in tabu_set:
                            continue
                        new_sol = relocate_in_routes(sol, r1, i, r2, pos)
                        cost = sum(instance.route_cost(depot, [depot]+rr+[depot], gamma, delta, alpha, beta) for rr in new_sol)
                        if cost < best_cost - 1e-12:
                            best_neighbor = new_sol
                            best_neighbor_cost = cost
                            best_move = move_id
                            break
                        elif cost < best_neighbor_cost - 1e-12:
                            best_neighbor = new_sol
                            best_neighbor_cost = cost
                            best_move = move_id
        # Swap
        for r1 in range(R):
            for i in range(len(sol[r1])):
                for r2 in range(r1, R):
                    start_j = i+1 if r1 == r2 else 0
                    for j in range(start_j, len(sol[r2])):
                        move_id = ('swap', r1, i, r2, j)
                        if move_id in tabu_set:
                            continue
                        new_sol = swap_in_routes(sol, r1, i, r2, j)
                        cost = sum(instance.route_cost(depot, [depot]+rr+[depot], gamma, delta, alpha, beta) for rr in new_sol)
                        if cost < best_cost - 1e-12:
                            best_neighbor = new_sol
                            best_neighbor_cost = cost
                            best_move = move_id
                            break
                        elif cost < best_neighbor_cost - 1e-12:
                            best_neighbor = new_sol
                            best_neighbor_cost = cost
                            best_move = move_id
        if best_neighbor is None:
            break
        sol = best_neighbor
        current_cost = best_neighbor_cost
        tabu_queue.append(best_move)
        tabu_set.add(best_move)
        if len(tabu_queue) > tenure:
            old_move = tabu_queue.pop(0)
            if old_move in tabu_set:
                tabu_set.remove(old_move)
        if current_cost < best_cost - 1e-12:
            best = deepcopy(sol)
            best_cost = current_cost
        elapsed = time.time() - start_time
        if checkpoint_callback:
            while next_cp_idx < len(CHECKPOINT_SECONDS) and elapsed >= CHECKPOINT_SECONDS[next_cp_idx]:
                checkpoint_callback(CHECKPOINT_SECONDS[next_cp_idx], deepcopy(best), best_cost, elapsed)
                next_cp_idx += 1
    return best

def rcl_insertion_routes(instance: VRPInstance, depot: int, routes: List[List[int]], alpha=0.4,
                         gamma=1.0, delta=1.0, beta=1.0, max_time=1800, checkpoint_callback=None):
    start_time = time.time()
    sol = deepcopy(routes)
    sol = [route[:] for route in sol]
    removal_count = max(1, int(0.15 * max(1, instance.n)))
    customers = [(r_idx, i) for r_idx, r in enumerate(sol) for i in range(len(r))]
    if not customers:
        return sol
    random.shuffle(customers)
    to_remove = customers[:min(removal_count, len(customers))]
    sol_after_rem, removed_nodes = remove_customers_from_routes(sol, to_remove)
    next_cp_idx = 0
    for node in removed_nodes:
        candidates = []
        for r_idx in range(len(sol_after_rem)):
            for pos in range(len(sol_after_rem[r_idx]) + 1):
                new_sol = deepcopy(sol_after_rem)
                new_sol[r_idx].insert(pos, node)
                cost = sum(instance.route_cost(depot, [depot]+rr+[depot], gamma, delta, alpha, beta)
                           for rr in new_sol)
                candidates.append((cost, r_idx, pos))
        if not candidates:
            continue
        candidates.sort(key=lambda x: x[0])
        min_cost = candidates[0][0]
        max_cost = candidates[-1][0]
        threshold = min_cost + alpha * (max_cost - min_cost)
        rcl = [c for c in candidates if c[0] <= threshold]
        _, r_idx, pos = random.choice(rcl)
        sol_after_rem[r_idx].insert(pos, node)
        elapsed = time.time() - start_time
        if checkpoint_callback:
            while next_cp_idx < len(CHECKPOINT_SECONDS) and elapsed >= CHECKPOINT_SECONDS[next_cp_idx]:
                total_cost = sum(instance.route_cost(depot, [depot] + r + [depot], gamma, delta, alpha, beta) for r in sol_after_rem)
                checkpoint_callback(CHECKPOINT_SECONDS[next_cp_idx], deepcopy(sol_after_rem), total_cost, elapsed)
                next_cp_idx += 1
    return sol_after_rem

def grasp_routes(instance: VRPInstance, depot: int, routes: List[List[int]],
                 alpha=0.4, removal_frac=0.15, max_iter=50,
                 gamma=1.0, delta=1.0, beta=1.0, max_time=1800, checkpoint_callback=None):
    def constructive(sol):
        return rcl_insertion_routes(instance, depot, sol, alpha=alpha, gamma=gamma, delta=delta, beta=beta, max_time=max_time, checkpoint_callback=checkpoint_callback)
    best_sol = deepcopy(routes)
    best_cost = sum(instance.route_cost(depot, [depot]+r+[depot], gamma, delta, alpha, beta) for r in best_sol)
    start_time = time.time()
    next_cp_idx = 0
    for it in range(max_iter):
        if (time.time() - start_time) >= max_time:
            break
        sol = constructive(routes)
        sol = first_improvement_routes(instance, depot, sol, op='2opt', gamma=gamma, delta=delta, alpha=alpha, beta=beta, max_time=max_time, checkpoint_callback=checkpoint_callback)
        sol = first_improvement_routes(instance, depot, sol, op='relocate', gamma=gamma, delta=delta, alpha=alpha, beta=beta, max_time=max_time, checkpoint_callback=checkpoint_callback)
        sol = first_improvement_routes(instance, depot, sol, op='swap', gamma=gamma, delta=delta, alpha=alpha, beta=beta, max_time=max_time, checkpoint_callback=checkpoint_callback)
        cost = sum(instance.route_cost(depot, [depot]+r+[depot], gamma, delta, alpha, beta) for r in sol)
        if cost < best_cost - 1e-12:
            best_sol = deepcopy(sol)
            best_cost = cost
        elapsed = time.time() - start_time
        if checkpoint_callback:
            while next_cp_idx < len(CHECKPOINT_SECONDS) and elapsed >= CHECKPOINT_SECONDS[next_cp_idx]:
                checkpoint_callback(CHECKPOINT_SECONDS[next_cp_idx], deepcopy(best_sol), best_cost, elapsed)
                next_cp_idx += 1
    return best_sol

# ---------- Multi-depot wrappers mapping (keeps names you used) ----------
def apply_per_depot(instance: VRPInstance, solution_dict: Dict[int, List[int]], func_routes, *args, **kwargs) -> Dict[int, List[int]]:
    out = {}
    for depot, seq in solution_dict.items():
        routes = parse_depot_sequence(seq, depot)
        new_routes = func_routes(instance, depot, routes, *args, **kwargs)
        out_seq = build_depot_sequence_from_routes(new_routes, depot)
        out[depot] = out_seq
    return out

