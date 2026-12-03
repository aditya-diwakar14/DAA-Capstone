
import csv
import os
import random
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from algorithms import (
    merge_sort_parcels,
    knapsack_packing,
    dijkstra,
    nearest_neighbor_tsp,
)


def generate_synthetic_data(num_parcels, num_nodes, capacity, seed=42):
    rng = random.Random(seed)
    nodes = ["Depot"] + [f"C{i}" for i in range(1, num_nodes)]

    # Build a connected weighted undirected graph
    graph = {node: {} for node in nodes}
    # Ensure connectivity via a random spanning tree first
    for i in range(1, len(nodes)):
        parent = rng.choice(nodes[:i])
        w = rng.randint(2, 20)
        graph[nodes[i]][parent] = w
        graph[parent][nodes[i]] = w

    # Add extra random edges for realistic road density
    extra_edges = num_nodes * 2
    for _ in range(extra_edges):
        u, v = rng.sample(nodes, 2)
        if v not in graph[u]:
            w = rng.randint(2, 25)
            graph[u][v] = w
            graph[v][u] = w

    parcels = []
    customer_nodes = nodes[1:]
    for i in range(1, num_parcels + 1):
        parcels.append({
            "id": f"P{i:03d}",
            "destination": rng.choice(customer_nodes),
            "weight": rng.randint(1, max(2, capacity // 4)),
            "priority": rng.randint(10, 100),
            "deadline": rng.randint(1, 12),
        })

    return parcels, graph, "Depot", capacity


def run_benchmarks():
    test_configs = [
        {"label": "Small",   "parcels": 20,  "nodes": 8,  "capacity": 30},
        {"label": "Medium",  "parcels": 80,  "nodes": 15, "capacity": 60},
        {"label": "Large",   "parcels": 200, "nodes": 30, "capacity": 120},
        {"label": "X-Large", "parcels": 400, "nodes": 50, "capacity": 200},
    ]

    results = []
    print("=" * 86)
    print(f"{'Size':<9} {'Parcels':<9} {'Nodes':<7} {'Cap':<6} "
          f"{'MergeSort(ms)':<15} {'Knapsack(ms)':<14} {'Dijkstra(ms)':<14} {'NN-TSP(ms)':<12}")
    print("-" * 86)

    for cfg in test_configs:
        parcels, graph, depot, cap = generate_synthetic_data(
            cfg["parcels"], cfg["nodes"], cfg["capacity"]
        )

        # 1. Merge Sort
        t0 = time.perf_counter()
        sorted_p = merge_sort_parcels(parcels, key="deadline")
        t_sort = (time.perf_counter() - t0) * 1000

        # 2. 0/1 Knapsack DP
        t0 = time.perf_counter()
        selected, _, _, _ = knapsack_packing(sorted_p, cap)
        t_dp = (time.perf_counter() - t0) * 1000

        # 3. Dijkstra (single source from Depot)
        t0 = time.perf_counter()
        dijkstra(graph, depot)
        t_dijk = (time.perf_counter() - t0) * 1000

        # 4. Nearest-Neighbor TSP on selected destinations
        dests = list(dict.fromkeys(p["destination"] for p in selected))
        t0 = time.perf_counter()
        nearest_neighbor_tsp(graph, depot, dests)
        t_tsp = (time.perf_counter() - t0) * 1000

        row = {
            "label": cfg["label"],
            "parcels": cfg["parcels"],
            "nodes": cfg["nodes"],
            "capacity": cap,
            "merge_sort_ms": round(t_sort, 4),
            "knapsack_ms": round(t_dp, 4),
            "dijkstra_ms": round(t_dijk, 4),
            "nn_tsp_ms": round(t_tsp, 4),
        }
        results.append(row)
        print(
            f"{row['label']:<9} {row['parcels']:<9} {row['nodes']:<7} {row['capacity']:<6} "
            f"{row['merge_sort_ms']:<15.4f} {row['knapsack_ms']:<14.4f} "
            f"{row['dijkstra_ms']:<14.4f} {row['nn_tsp_ms']:<12.4f}"
        )

    print("=" * 86)

    out_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(out_dir, exist_ok=True)

    # Save CSV
    csv_path = os.path.join(out_dir, "benchmark_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved CSV results -> {csv_path}")

    # Plot Chart
    labels = [f"{r['label']}\n(n={r['parcels']}, V={r['nodes']})" for r in results]
    x = range(len(labels))

    plt.figure(figsize=(9, 5.2))
    plt.plot(x, [r["merge_sort_ms"] for r in results], marker="o", linewidth=2, label="Merge Sort O(n log n)")
    plt.plot(x, [r["knapsack_ms"] for r in results], marker="s", linewidth=2, label="0/1 Knapsack DP O(n·W)")
    plt.plot(x, [r["dijkstra_ms"] for r in results], marker="^", linewidth=2, label="Dijkstra O((V+E) log V)")
    plt.plot(x, [r["nn_tsp_ms"] for r in results], marker="d", linewidth=2, label="Nearest-Neighbor TSP")

    plt.xticks(list(x), labels)
    plt.ylabel("Execution Time (ms)")
    plt.xlabel("Dataset Scale (n = Parcels, V = Graph Nodes)")
    plt.title("Mini-Courier Planner: Runtime Comparison Across Dataset Sizes")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    chart_path = os.path.join(out_dir, "runtime_comparison.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Saved runtime chart -> {chart_path}")


if __name__ == "__main__":
    run_benchmarks()
