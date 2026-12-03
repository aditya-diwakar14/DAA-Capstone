

import heapq



# PHASE 2A: MERGE SORT (PARCEL PRIORITIZATION)

def merge_sort_parcels(parcels, key="deadline"):
  
    if len(parcels) <= 1:
        return parcels[:]

    mid = len(parcels) // 2
    left = merge_sort_parcels(parcels[:mid], key=key)
    right = merge_sort_parcels(parcels[mid:], key=key)

    return _merge(left, right, key=key)


def _comes_before(a, b, key):
    if key == "deadline":
        if a["deadline"] != b["deadline"]:
            return a["deadline"] < b["deadline"]
        return a["priority"] > b["priority"]
    else:  # priority descending
        if a["priority"] != b["priority"]:
            return a["priority"] > b["priority"]
        return a["deadline"] < b["deadline"]


def _merge(left, right, key):
    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        if _comes_before(left[i], right[j], key):
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged



# PHASE 2B: 0/1 KNAPSACK DYNAMIC PROGRAMMING (BOX / VAN FILLING)

def knapsack_packing(parcels, capacity):
  
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    # Build DP table bottom-up
    for i in range(1, n + 1):
        w_i = parcels[i - 1]["weight"]
        v_i = parcels[i - 1]["priority"]
        for w in range(capacity + 1):
            if w_i <= w:
                include = v_i + dp[i - 1][w - w_i]
                exclude = dp[i - 1][w]
                dp[i][w] = include if include > exclude else exclude
            else:
                dp[i][w] = dp[i - 1][w]

    # Backtrack to find selected parcels
    selected = []
    w = capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            parcel = parcels[i - 1]
            selected.append(parcel)
            w -= parcel["weight"]

    selected.reverse()
    total_weight = sum(p["weight"] for p in selected)
    return selected, dp[n][capacity], total_weight, dp



# PHASE 3A: DIJKSTRA'S ALGORITHM (SHORTEST PATHS ON CUSTOMER GRAPH)

def dijkstra(graph, start):
   
    distances = {node: float("inf") for node in graph}
    predecessors = {node: None for node in graph}
    distances[start] = 0

    pq = [(0, start)]
    visited = set()

    while pq:
        curr_dist, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)

        for v, weight in graph[u].items():
            if v in visited:
                continue
            new_dist = curr_dist + weight
            if new_dist < distances[v]:
                distances[v] = new_dist
                predecessors[v] = u
                heapq.heappush(pq, (new_dist, v))

    return distances, predecessors


def reconstruct_path(predecessors, start, target):
    """Reconstructs the shortest node sequence from start to target."""
    path = []
    curr = target
    while curr is not None:
        path.append(curr)
        if curr == start:
            break
        curr = predecessors[curr]
    path.reverse()
    return path if path and path[0] == start else []



# PHASE 3B: NEAREST-NEIGHBOR TSP APPROXIMATION (OVERALL DELIVERY ROUTE)

def nearest_neighbor_tsp(graph, depot, destinations):
    
    unique_stops = list(dict.fromkeys(destinations))
    if not unique_stops:
        return [depot], 0, []

    required_nodes = [depot] + [s for s in unique_stops if s != depot]
    dist_cache = {}
    pred_cache = {}
    for node in required_nodes:
        d, p = dijkstra(graph, node)
        dist_cache[node] = d
        pred_cache[node] = p

    unvisited = set(s for s in unique_stops if s != depot)
    route_stops = [depot]
    leg_details = []
    total_distance = 0
    current = depot

    while unvisited:
        nearest = min(unvisited, key=lambda node: dist_cache[current][node])
        leg_dist = dist_cache[current][nearest]
        if leg_dist == float("inf"):
            raise ValueError(f"Destination '{nearest}' is unreachable from '{current}'.")

        leg_path = reconstruct_path(pred_cache[current], current, nearest)
        leg_details.append({
            "from": current,
            "to": nearest,
            "distance": leg_dist,
            "road_path": leg_path
        })
        total_distance += leg_dist
        route_stops.append(nearest)
        unvisited.remove(nearest)
        current = nearest

    # Return to depot
    return_dist = dist_cache[current][depot]
    return_path = reconstruct_path(pred_cache[current], current, depot)
    leg_details.append({
        "from": current,
        "to": depot,
        "distance": return_dist,
        "road_path": return_path
    })
    total_distance += return_dist
    route_stops.append(depot)

    return route_stops, total_distance, leg_details
