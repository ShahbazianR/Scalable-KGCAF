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



from copy import deepcopy
import math
import random
from typing import List, Tuple, Dict, Any
import math

class VRPInstance:
    def __init__(self, distance_matrix, time_windows=None, service_times=None):
        self.dist = distance_matrix
        self.n = int(math.sqrt(len(distance_matrix)))
        print("Num Customers:", self.n)
        # default wide time windows if not provided
        self.time_windows = time_windows if time_windows is not None else [(0.0, 1e9) for _ in range(self.n)]
        self.service_times = service_times if service_times is not None else [0.0 for _ in range(self.n)]

    def travel_time(self, i: int, j: int) -> float:
        return self.dist[(i,j)]

    def route_distance(self, depot: int, route: List[int]) -> float:
        """Compute route distance where route is list of customer nodes (no depot included)."""
        if not route or len(route) <3:
            return 0.0
        return sum(self.dist[(route[i-1],route[i])] for i in range(len(route)))


    def route_time_penalty(self, depot: int, tour: List[int], alpha: float, beta: float) -> float:
        """Compute time-window penalty with no waiting (same formula as before)."""
        if not tour or len(tour) <3:
            return 0.0

        route_service_time = 0
        route_tw_violation = 0
        route = deepcopy(tour)[1:-1]
        total_time = self.dist[(tour[0],route[0])]

        ind = 0
        while ind < len(route)-1:
            i = route[ind]
            j = route[ind+1]
            dist_ij = distance_matrix[(i,j)]
            if i in self.service_times.keys():
                route_service_time += self.service_times[i]

                if total_time > self.time_windows[i][1]:
                    route_tw_violation += beta*(total_time-self.time_windows[i][1])
                elif total_time < self.time_windows[i][0]:
                    route_tw_violation += alpha*(self.time_windows[i][0]-total_time)
                    total_time = self.time_windows[i][0]

            total_time += route_service_time
            total_time += dist_ij
            ind += 1

        # time_cost = route_service_time + route_tw_violation
        time_cost = route_tw_violation
        return time_cost


    def route_cost(self, depot: int, route: List[int], gamma: float, delta: float, alpha: float, beta: float) -> float:
        return gamma * self.route_distance(depot, route) + delta * self.route_time_penalty(depot, route, alpha, beta)

    def solution_cost_multi(self, solution_dict: Dict[int, List[int]], gamma: float, delta: float, alpha: float, beta: float) -> float:
        """Compute cost of multi-depot solution in your dict format."""
        total = 0.0
        for depot, seq in solution_dict.items():
            routes = parse_depot_sequence(seq, depot)
            for r in routes:
                total += self.route_cost(depot, r, gamma, delta, alpha, beta)
        return total

import numpy as np
import pickle

def read_from_pickle(path, return_numpy=True, num_samples=None):
    """Read dataset from file (pickle) and return as NumPy arrays or raw objects."""

    objects = []
    with open(path, "rb") as openfile:
        while True:
            try:
                objects.append(pickle.load(openfile))
            except EOFError:
                break

    objects = objects[0]  # unpack first element
    depo, graphs, demand, time_windows, service_times = objects

    if return_numpy:
        # Convert to numpy arrays
        depo = np.array(depo)
        graphs = np.array(graphs, dtype=object)  # graphs may be jagged
        demand = np.array(demand)
        time_windows = np.array(time_windows)
        service_times = np.array(service_times)

        if num_samples is not None:
            return (
                depo[:num_samples],
                graphs[:num_samples],
                demand[:num_samples],
                time_windows[:num_samples],
                service_times[:num_samples],
            )
        else:
            return (depo, graphs, demand, time_windows, service_times)
    else:
        return objects

## this function creates the inital vectors for nodes in the graph, extracting their information from data instances
def create_vectors(custs, depots, demands, time_windows, service_times):
    batch_size = custs.shape[0]
    n_custs = custs.shape[1]
    n_depots = depots.shape[1]

    custs_vectors = np.zeros(shape=(batch_size, n_custs, 6)) ## Each vector contains:location(2), demand(1), time_window(2), service_time(1)
    depot_vectors = np.zeros(shape=(batch_size, n_depots, 6))

    for batch in range(batch_size):
        for n_c in range(n_custs):
            location = custs[batch][n_c].numpy()
            demand = demands[batch][n_c].numpy()
            tw = time_windows[batch][n_c].numpy()
            st = service_times[batch][n_c].numpy()
            custs_vectors[batch][n_c][0], custs_vectors[batch][n_c][1] = location
            custs_vectors[batch][n_c][2] = demand
            custs_vectors[batch][n_c][3], custs_vectors[batch][n_c][4] = tw
            custs_vectors[batch][n_c][5] = st

        for n_d in range(n_depots):
            location = depots[batch][n_d].numpy()
            demand = 0
            tw = [0, 1]
            depot_vectors[batch][n_d][0], depot_vectors[batch][n_d][1] = location
            depot_vectors[batch][n_d][2] = demand
            depot_vectors[batch][n_d][3], depot_vectors[batch][n_d][4] = tw
            depot_vectors[batch][n_d][5] = 0

    return custs_vectors, depot_vectors



def parse_depot_sequence(seq: List[int], depot_id: int) -> List[List[int]]:
    """
    Parse a depot-separated sequence into list of routes.
    Example: depot_id=0, seq=[0,10,12,0,0,5,6,0] -> [[10,12],[5,6]]
    Rules:
      - tokens equal to depot_id are separators.
      - consecutive depot separators indicate empty route between (ignored).
      - leading or trailing depot tokens produce empty segments (ignored).
    """
    routes = []
    current = []
    for token in seq:
        if token == depot_id:
            if current:
                routes.append([depot_id] + current + [depot_id])
                current = []
            else:
                # consecutive depot separator or start; ignore (no empty route)
                current = []
        else:
            current.append(token)
    if current:
        # if last segment without trailing depot, treat as a route
        routes.append(current)
    return routes

def build_depot_sequence_from_routes(routes: List[List[int]], depot_id: int) -> List[int]:
    """
    Build depot-separated sequence from list-of-routes.
    Example: depot_id=0, routes=[[10,12],[5,6]] -> [0,10,12,0,0,5,6,0]
    Uses pattern: start with depot, then route, separator depot, separator depot between routes, etc.
    We'll follow the pattern in user's example where they place two depot tokens between routes:
      [depot, r1..., depot, depot, r2..., depot, depot, r3..., depot]
    To match that, we will place: depot, r1, depot, depot, r2, depot, depot, ...
    Final sequence always ends with depot.
    """
    seq = []
    if not routes:
        return [depot_id]
    # Start with depot before first route
    seq.append(depot_id)
    for idx, r in enumerate(routes):
        seq.extend(r)
        seq.append(depot_id)
        # If not last route, add an extra depot as separator (to match the example)
        if idx != len(routes) - 1:
            seq.append(depot_id)
    return seq

import time
import ast
from copy import deepcopy

# --- helper functions to compute distance and time-penalty totals for the multi-depot dict solution ---
def compute_total_distance_and_timepenalty(instance: VRPInstance, solution_dict: dict, alpha=1.0, beta=1.0):
    """Return (total_distance, total_time_penalty) for solution_dict in your multi-depot format."""
    total_dist = 0.0
    total_time_pen = 0.0
    for depot, seq in solution_dict.items():
        routes = parse_depot_sequence(seq, depot)
        for r in routes:
            total_dist += instance.route_distance(depot, r)
            total_time_pen += instance.route_time_penalty(depot, r, alpha, beta)
    return total_dist, total_time_pen


# -----------------------
# Compute Euclidean distance matrix from coords dict
# -----------------------
from scipy.spatial import distance
def compute_distances(clients):
    distances = dict()
    for from_client in clients.keys():
        for to_client in clients.keys():
            distances[(from_client, to_client)] = distance.euclidean(clients[from_client], clients[to_client])
    return distances


# -----------------------
# VRPInstance and utility functions
# -----------------------
class VRPInstance:
    def __init__(self, distance_matrix: Dict[Tuple[int,int], float], time_windows=None, service_times=None):
        self.dist = distance_matrix
        # infer n as max node id + 1
        node_ids = sorted({i for i,_ in distance_matrix.keys()} | {j for _,j in distance_matrix.keys()})
        self.n = (max(node_ids) + 1) if node_ids else 0
        print("Num Nodes (including depots):", self.n)
        self.time_windows = time_windows if time_windows is not None else {i:(0.0,1e9) for i in range(self.n)}
        self.service_times = service_times if service_times is not None else {i:0.0 for i in range(self.n)}

    def travel_time(self, i: int, j: int) -> float:
        return self.dist[(i,j)]

    def route_distance(self, depot: int, route: List[int]) -> float:
        """Compute route distance where route is list of nodes including depot at ends or customers only."""
        if not route or len(route) < 2:
            return 0.0
        return sum(self.dist[(route[i-1],route[i])] for i in range(len(route)))

    
    def route_time_penalty(self, depot: int, tour: List[int], alpha: float, beta: float) -> float:
        """Compute time-window penalty along a given tour (tour format: [depot, c1, c2, ..., depot])."""
        if not tour or len(tour) < 3:
            return 0.0
        total_time = 0.0
        time_pen = 0.0
        # start from depot to first customer
        for idx in range(1, len(tour)):
            prev = tour[idx-1]
            cur = tour[idx]
            travel = self.dist[(prev, cur)]
            total_time += travel
            # if cur is customer (not depot end)
            if cur != tour[-1]:
                st = self.service_times.get(cur, 0.0)
                tw = self.time_windows.get(cur, (0.0, 1e9))
                # waiting handled minimally: penalize early/late but do not add waiting in total_time
                if total_time < tw[0]:
                    time_pen += alpha * (tw[0] - total_time)
                    total_time = tw[0]
                elif total_time > tw[1]:
                    time_pen += beta * (total_time - tw[1])
                total_time += st
        return time_pen



    def route_cost(self, depot: int, route: List[int], gamma: float, delta: float, alpha: float, beta: float) -> float:
        # route expected as either [depot, c1...ck, depot] or customer-only list
        if route and route[0] != depot:
            tour = [depot] + route + [depot]
        else:
            tour = route
        dist = self.route_distance(depot, tour)
        tp = self.route_time_penalty(depot, tour, alpha, beta)
        return gamma * dist + delta * tp

    def solution_cost_multi(self, solution_dict: Dict[int, List[int]], gamma: float, delta: float, alpha: float, beta: float) -> float:
        total = 0.0
        for depot, seq in solution_dict.items():
            routes = parse_depot_sequence(seq, depot)
            for r in routes:
                total += self.route_cost(depot, r, gamma, delta, alpha, beta)
        return total

# -----------------------
# Parsing utils 
# -----------------------
def parse_depot_sequence(seq: List[int], depot_id: int) -> List[List[int]]:
    routes = []
    current = []
    for token in seq:
        if token == depot_id:
            if current:
                routes.append([depot_id] + current + [depot_id])
                current = []
            else:
                current = []
        else:
            current.append(token)
    if current:
        routes.append([depot_id] + current + [depot_id])
    # convert routes to customer-only lists for internal heuristics (without depot ends)
    cust_routes = []
    for r in routes:
        if len(r) >= 3:
            cust_routes.append(r[1:-1])
    return cust_routes

def build_depot_sequence_from_routes(routes: List[List[int]], depot_id: int) -> List[int]:
    seq = []
    if not routes:
        return [depot_id]
    seq.append(depot_id)
    for idx, r in enumerate(routes):
        seq.extend(r)
        seq.append(depot_id)
        if idx != len(routes) - 1:
            seq.append(depot_id)
    return seq

# -----------------------
# Compute total distance and time penalty per multi-depot solution dict
# -----------------------
def compute_total_distance_and_timepenalty(instance: VRPInstance, solution_dict: Dict[int, List[int]], alpha=1.0, beta=1.0) -> Tuple[float,float]:
    total_dist = 0.0
    total_time_pen = 0.0
    for depot, seq in solution_dict.items():
        routes = parse_depot_sequence(seq, depot)
        for r in routes:
            # r is customer-only route, make tour with depot endpoints
            tour = [depot] + r + [depot]
            total_dist += instance.route_distance(depot, tour)
            total_time_pen += instance.route_time_penalty(depot, tour, alpha, beta)
    return total_dist, total_time_pen

# -----------------------
# Utility: flatten routes for distance (customer-only list-of-routes)
# -----------------------
def flatten_routes_for_distance(routes: List[List[int]]) -> List[int]:
    # returns tour-like sequence per depot: [depot, c1,c2, depot,...] not needed here
    flat = []
    for r in routes:
        flat.extend(r)
    return flat
