import math
import random
import numpy as np
from collections import defaultdict, deque
from multiprocessing import Pool, cpu_count
from pathlib import Path
import time

BASE_DIR = Path(__file__).resolve().parent

class Point:

    def __init__(self, id, coordinates, group, dataset=None):
        self.id = id
        self.coordinates = np.asarray(coordinates, dtype=float)
        self.group = group
        self.dataset = dataset
    def __repr__(self):
        return (
            f"Point(id={self.id}, group={self.group}, "
            f"dataset={self.dataset}, coord={self.coordinates})"
        )


def get_distance(point1, point2, metric="l1"):

    if point1.dataset == "sushia" and point2.dataset == "sushia":
        dist = 0
        point1_list = list(point1.coordinates)
        point2_list = list(point2.coordinates)
        for i in range(10):
            for j in range(i + 1, 10):
                ord1 = point1_list.index(i) - point1_list.index(j)
                ord2 = point2_list.index(i) - point2_list.index(j)
                if ord1 * ord2 < 0:
                    dist += 1
        return dist

    if metric == "l2":
        return np.linalg.norm(point1.coordinates - point2.coordinates)

    elif metric == "l1":
        return float(np.abs(point1.coordinates - point2.coordinates).sum())

    else:
        raise ValueError(f"Unsupported metric: {metric}")

def covering_radius(S, X):

    if len(S) == 0:
        return float("inf")
    max_dist = 0.0
    for x in X:
        best = float("inf")
        for s in S:
            d = get_distance(x, s)
            best = min(best, d)
        max_dist = max(max_dist, best)
    return max_dist

def greedy_k_center(points, k):


    centers = [points[0]]
    dist = [float("inf")] * len(points)
    for _ in range(k - 1):
        for i, p in enumerate(points):
            d = get_distance(p, centers[-1])
            dist[i] = min(dist[i], d)
        idx = np.argmax(dist)
        centers.append(points[idx])
    for i, p in enumerate(points):
        dist[i] = min(
            get_distance(p, c)
            for c in centers
        )
    r = max(dist) / 2
    return centers, r


def maximal_independent_set(points, tau, metric="l1"):


    independent_set = []
    for p in points:
        conflict = False
        for q in independent_set:
            if get_distance(p, q, metric) <= 2 * tau:
                conflict = True
                break
        if not conflict:
            independent_set.append(p)
    return independent_set


def fair_replacements(X, R, r):
    groups = defaultdict(list)
    for p in X:
        groups[p.group].append(p)
    N = []
    seen = set()
    for c in R:
        for g, pts in groups.items():
            best_p = None
            best_dist = float("inf")
            for p in pts:
                d = get_distance(p, c)
                if d <= r and d < best_dist:
                    best_dist = d
                    best_p = p
            if best_p is not None and best_p.id not in seen:
                N.append(best_p)
                seen.add(best_p.id)

    return N


def split_by_blocksize(X, blocksize):

    blocks = []
    for i in range(0, len(X), blocksize):
        blocks.append(X[i:i + blocksize])
    return blocks

def local_machine(Xi, k):
    Ri, ri = greedy_k_center(Xi, k)
    Ni = fair_replacements(Xi, Ri, 2*ri)
    return Ni, ri

def local_machine_batch(blocks, k, K=None):
    batch_N = []
    batch_maxr = 0.0
    batch_F = []
    for block in blocks:
        Ni, ri = local_machine(block, k)
        batch_N.extend(Ni)
        batch_maxr = max(batch_maxr, ri)
        if K is not None:
            counts = [0] * len(K)
            Fi = []
            for p in block:
                if counts[p.group] < K[p.group]:
                    Fi.append(p)
                    counts[p.group] += 1
            batch_F.extend(Fi)
    if K is not None:
        return batch_N, batch_maxr, batch_F
    return batch_N, batch_maxr

def split_blocks_for_workers(blocks, worker_count):
    grouped_blocks = [[] for _ in range(worker_count)]
    for idx, block in enumerate(blocks):
        grouped_blocks[idx % worker_count].append(block)
    return [group for group in grouped_blocks if group]

def local_machine_parallel(X, blocksize, k, num_processes=None, K=None):
    M = split_by_blocksize(X, blocksize)
    if not M:
        return ([], 0.0) if K is None else ([], 0.0, [])
    worker_count = num_processes
    if worker_count is None:
        worker_count = min(len(M), cpu_count() or 1)
    else:
        worker_count = max(1, min(worker_count, len(M)))
    grouped_blocks = split_blocks_for_workers(M, worker_count)
    all_N = []
    all_F = []
    r_list = []
    with Pool(processes=worker_count) as pool:
        for result in pool.starmap(local_machine_batch, [(group, k, K) for group in grouped_blocks]):
            Ni, ri = result[:2]
            all_N.extend(Ni)
            r_list.append(ri)
            if K is not None:
                all_F.extend(result[2])

    maxr = max(r_list)

    if K is not None:
        return all_N, maxr, all_F
    return all_N, maxr


def build_adj(S, N, groups, tau):
    adj = defaultdict(list)

    for s in S:
        for h, pts in groups.items():
            for u in pts:
                if get_distance(s, u) <= 5 * tau:
                    adj[s].append(h)
                    break

    return adj


class HopcroftKarp:
    def __init__(self, U, V, adj):
        self.U = U
        self.V = V
        self.adj = adj
        self.pairU = {u: None for u in U}
        self.pairV = {v: None for v in V}
        self.dist = {}

    def bfs(self):
        q = deque()

        for u in self.U:
            if self.pairU[u] is None:
                self.dist[u] = 0
                q.append(u)
            else:
                self.dist[u] = float("inf")

        found = False

        while q:
            u = q.popleft()
            for v in self.adj.get(u, []):
                if self.pairV[v] is None:
                    found = True
                else:
                    u2 = self.pairV[v]
                    if self.dist[u2] == float("inf"):
                        self.dist[u2] = self.dist[u] + 1
                        q.append(u2)

        return found

    def dfs(self, u):
        for v in self.adj.get(u, []):
            if self.pairV[v] is None or (
                self.dist[self.pairV[v]] == self.dist[u] + 1
                and self.dfs(self.pairV[v])
            ):
                self.pairU[u] = v
                self.pairV[v] = u
                return True

        self.dist[u] = float("inf")
        return False

    def max_matching(self):
        while self.bfs():
            for u in self.U:
                if self.pairU[u] is None:
                    self.dfs(u)
        return self.pairU


def build_adj(S, groups, K, tau):
    adj = defaultdict(list)
    m = len(K)

    for s in S:
        for h in range(m):

            feasible = False
            for u in groups[h]:
                if get_distance(s, u) <= 5 * tau:
                    feasible = True
                    break

            if feasible:
                for j in range(K[h]):
                    adj[s].append((h, j))

    return adj


def find_feasible_solution(S, N, K, tau, F=None):

    groups = defaultdict(list)
    for p in N:
        groups[p.group].append(p)
    V = []
    node_to_group = {}
    m = len(K)
    for h in range(m):
        for j in range(K[h]):
            v = (h, j)
            V.append(v)
            node_to_group[v] = h

    U = S
    adj = build_adj(S, groups, K, tau)


    hk = HopcroftKarp(U, V, adj)
    pairU = hk.max_matching()

    unmatched = [s for s in U if pairU[s] is None]
    if len(unmatched) > 0:
        return None
    S_hat = []

    for s in U:
        v = pairU[s]
        if v is None:
            continue

        h = node_to_group[v]

        best = None
        best_d = float("inf")

        for u in groups[h]:
            d = get_distance(s, u)
            if d <= 5 * tau and d < best_d:
                best_d = d
                best = u

        if best is not None:
            S_hat.append(best)

    if F is not None:
        unique = {}
        for p in S_hat:
            unique.setdefault(p.id, p)
        S_hat = list(unique.values())
    reserve_groups = defaultdict(list)
    for p in F or []:
        reserve_groups[p.group].append(p)
    current_count = defaultdict(int)
    for p in S_hat:
        current_count[p.group] += 1

    for h in range(len(K)):
        while current_count[h] < K[h]:
            best_candidate = None
            best_dist = -1

            for p in groups[h]:
                if p in S_hat:
                    continue

                if len(S_hat) == 0:
                    dist_to_S = float("inf")
                else:
                    dist_to_S = min(
                        get_distance(p, s)
                        for s in S_hat
                    )

                if dist_to_S > best_dist:
                    best_dist = dist_to_S
                    best_candidate = p

            if best_candidate is None and F is not None:
                selected_ids = {p.id for p in S_hat}
                for p in reserve_groups[h]:
                    if p.id in selected_ids:
                        continue
                    dist_to_S = min(
                        (get_distance(p, s) for s in S_hat),
                        default=float("inf")
                    )
                    if dist_to_S > best_dist:
                        best_dist = dist_to_S
                        best_candidate = p
            if best_candidate is None:
                if F is not None:
                    return None
                break

            S_hat.append(best_candidate)
            current_count[h] += 1

    print("Finish S_hat")
    return S_hat

def load_sushi_points(K, dataset='sushia'):

    points = []
    num_groups = len(K)
    if dataset == 'sushia':
        coord_file = "sushi3-2016/sushi3a.5000.10.order"
    else:
        coord_file = "sushi3-2016/sushi3b.5000.10.score"
    with open(coord_file, "r") as data_file, \
         open("sushi3-2016/sushi3.udata", "r") as group_file:
        if dataset == 'sushia':
            data_file.readline()
        idx = 0
        while True:
            data_line = data_file.readline()
            attr_line = group_file.readline()
            if not data_line or not attr_line:
                break
            coord_parts = data_line.strip().split()

            coordinates = np.array(coord_parts[2:], dtype=float)
            attr_list = attr_line.strip().split('\t')
            gender = int(attr_list[1])
            age_group = int(attr_list[2])
            if num_groups == 12:
                group = 6 * gender + age_group
            elif num_groups == 6:
                group = age_group
            elif num_groups == 2:
                group = gender
            else:
                raise ValueError("K must have length 2, 6, or 12 for sushi")

            point = Point(
                id=idx,
                coordinates=coordinates,
                group=group,
                dataset=dataset
            )
            points.append(point)
            idx += 1
    return points

def load_celeba_points(K):


    points = []
    num_groups = len(K)

    with open("celeba/img_align_celeba_features.dat", "r") as data_file, \
         open("celeba/list_attr_celeba.txt", "r") as group_file:
        group_file.readline()
        group_file.readline()
        idx = 0
        for _ in range(5000):
            data_line = data_file.readline()
            attr_line = group_file.readline()
            if not data_line or not attr_line:
                break

            data_line = data_line.strip()
            if not data_line:
                continue

            coordinates = np.fromstring(data_line, sep=",")
            attr_parts = attr_line.split()

            if num_groups == 2:
                group = 0 if attr_parts[21] == '1' else 1
            elif num_groups == 4:
                val1 = attr_parts[21]
                val2 = attr_parts[40]
                if val1 == '1':
                    group = 0 if val2 == '1' else 1
                else:
                    group = 2 if val2 == '1' else 3
            else:
                raise ValueError("K must have length 2 or 4")

            point = Point(
                id=idx,
                coordinates=coordinates,
                group=group
            )

            points.append(point)
            idx += 1

    return points


def load_adult_points(K):
    points = []
    race_list = [
        'Black',
        'White',
        'Asian-Pac-Islander',
        'Amer-Indian-Eskimo',
        'Other'
    ]
    with (BASE_DIR / "Adult" / "adult_normed.csv").open("r") as data_file, \
         (BASE_DIR / "Adult" / "adult_attr.data").open("r") as group_file:
        idx = 0
        for _ in range(32561):
            data_line = data_file.readline()
            attr_line = group_file.readline()
            if not data_line or not attr_line:
                break
            coordinates = np.fromstring(data_line.strip(), sep=",")
            attr_list = [x.strip() for x in attr_line.split(",")]
            if len(attr_list) < 10:
                continue
            gender = 0 if attr_list[9] == 'Male' else 1
            try:
                race = race_list.index(attr_list[8])
            except:
                continue
            if len(K) == 10:
                group = 5 * gender + race
            elif len(K) == 5:
                group = race
            elif len(K) == 2:
                group = gender
            else:
                raise ValueError("K must be 2 / 5 / 10")
            point = Point(
                id=idx,
                coordinates=coordinates,
                group=group
            )
            points.append(point)
            idx += 1

    return points

def load_syn(n):

    coord_file = f"syne_newgroup/new_syn_{group_num}.csv"
    group_file = f"syne_newgroup/new_syn_groups_{group_num}.txt"


    points = []

    with open(coord_file, "r") as data_f, open(group_file, "r") as group_f:

        idx = 0

        while True:

            data_line = data_f.readline()
            group_line = group_f.readline()

            if not data_line or not group_line:
                break

            coordinates = np.fromstring(
                data_line.strip(),
                sep=","
            )

            group = int(group_line.strip())

            points.append(
                Point(
                    id=idx,
                    coordinates=coordinates,
                    group=group
                )
            )

            idx += 1

    return points

if __name__ == "__main__":
    global group_num
    group_num = 2
    K = [60, 60]

    allK = sum(K)
    blocksize=1305
    num_processes = 8

    X = load_adult_points(K)


    greedyX,geeedyr = greedy_k_center(X,allK)
    cost_greedy = covering_radius(greedyX,X)
    print("greedy_kcenter", cost_greedy)
    start_time = time.time()
    N, maxr, F = local_machine_parallel(X, blocksize, allK, num_processes=num_processes, K=K)
    eps = 0.1
    tau = maxr
    while True:
        S = maximal_independent_set(N, tau)
        if len(S) > allK:
            tau *= (1 + eps)
            continue

        result = find_feasible_solution(S, N, K, tau, F=F)
        if result is not None:
            end_time=time.time()
            print("Cost=", covering_radius(result,X))
            print("Time=", end_time-start_time)
            print("SUCCESS")
            print("solution size =", len(result))
            print("ratio = " , covering_radius(result,X)/cost_greedy)
            break

        tau *= (1 + eps)
