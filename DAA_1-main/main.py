"""
main.py
Entry point for the Mini-Courier Planner Capstone Project.
Runs the complete pipeline:
  1. Load dataset (parcels, van capacity, road graph)
  2. Sort parcels via Merge Sort (by deadline or priority)
  3. Select optimal parcels via 0/1 Knapsack DP
  4. Compute shortest paths via Dijkstra's Algorithm
  5. Plan delivery tour via Nearest-Neighbor TSP Approximation
"""

import argparse
import json
import os
import time
from algorithms import (
    merge_sort_parcels,
    knapsack_packing,
    dijkstra,
    reconstruct_path,
    nearest_neighbor_tsp,
)


def load_dataset(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def print_parcels_table(title, parcels):
    print(f"\n--- {title} ---")
    print(f"{'ID':<8} {'Destination':<14} {'Weight(kg)':<12} {'Priority':<10} {'Deadline(hr)':<12}")
    print("-" * 58)
    for p in parcels:
        print(
            f"{p['id']:<8} {p['destination']:<14} {p['weight']:<12} "
            f"{p['priority']:<10} {p['deadline']:<12}"
        )


def print_dp_table_preview(dp, parcels, capacity):
    """Prints the DP table cleanly when small enough for terminal display."""
    if len(parcels) <= 10 and capacity <= 20:
        print("\n--- 0/1 Knapsack DP Table (Rows: Parcels 0..n, Cols: Capacity 0..W) ---")
        header = "Item\Cap | " + " ".join(f"{w:>3}" for w in range(capacity + 1))
        print(header)
        print("-" * len(header))
        for i, row in enumerate(dp):
            label = "0 (None)" if i == 0 else f"{i} ({parcels[i - 1]['id']})"
            print(f"{label:<8} | " + " ".join(f"{val:>3}" for val in row))
    else:
        print(f"\n[DP Table computed: {len(parcels) + 1} rows x {capacity + 1} cols — omitted for brevity]")


def run_planner(dataset_path, sort_by="deadline", show_dp=True):
    data = load_dataset(dataset_path)
    depot = data["depot"]
    capacity = data["van_capacity"]
    parcels = data["parcels"]
    graph = data["graph"]

    print("=" * 68)
    print(f"MINI-COURIER PLANNER  |  Dataset: {os.path.basename(dataset_path)}")
    print(f"Depot: {depot}  |  Van Capacity: {capacity} kg  |  Total Parcels: {len(parcels)}")
    print("=" * 68)

    # Step 1: Merge Sort
    t0 = time.perf_counter()
    sorted_parcels = merge_sort_parcels(parcels, key=sort_by)
    t_sort = (time.perf_counter() - t0) * 1000
    print_parcels_table(f"Phase 2A: Parcels Sorted by {sort_by.upper()} (Merge Sort)", sorted_parcels)

    # Step 2: 0/1 Knapsack DP
    t0 = time.perf_counter()
    selected, max_priority, total_weight, dp = knapsack_packing(sorted_parcels, capacity)
    t_dp = (time.perf_counter() - t0) * 1000

    if show_dp:
        print_dp_table_preview(dp, sorted_parcels, capacity)

    print_parcels_table("Phase 2B: Optimal Packing Plan (0/1 Knapsack DP)", selected)
    print(f"Total Weight Packed : {total_weight} / {capacity} kg")
    print(f"Total Priority Value: {max_priority}")
    print(f"Parcels Selected    : {len(selected)} out of {len(parcels)}")

    # Step 3: Dijkstra from Depot
    t0 = time.perf_counter()
    distances, predecessors = dijkstra(graph, depot)
    t_dijkstra = (time.perf_counter() - t0) * 1000

    destinations = list(dict.fromkeys(p["destination"] for p in selected))
    print(f"\n--- Phase 3A: Shortest Paths from {depot} (Dijkstra's Algorithm) ---")
    for dest in destinations:
        path = reconstruct_path(predecessors, depot, dest)
        print(f"  {depot} -> {dest:<10} | Distance: {distances[dest]:>4} km | Path: {' -> '.join(path)}")

    # Step 4: Nearest-Neighbor TSP
    t0 = time.perf_counter()
    route_stops, total_dist, leg_details = nearest_neighbor_tsp(graph, depot, destinations)
    t_tsp = (time.perf_counter() - t0) * 1000

    print("\n--- Phase 3B: Optimized Delivery Tour (Nearest-Neighbor TSP) ---")
    print("Stop Sequence :", " -> ".join(route_stops))
    print(f"Total Distance: {total_dist} km")
    print("\nDetailed Route Legs:")
    for idx, leg in enumerate(leg_details, start=1):
        print(
            f"  Leg {idx}: {leg['from']} -> {leg['to']} "
            f"({leg['distance']} km) via [{' -> '.join(leg['road_path'])}]"
        )

    # Step 5: Runtime Summary
    print("\n--- Runtime Breakdown (Current Run) ---")
    print(f"  Merge Sort          : {t_sort:.4f} ms")
    print(f"  0/1 Knapsack DP     : {t_dp:.4f} ms")
    print(f"  Dijkstra (1 source) : {t_dijkstra:.4f} ms")
    print(f"  Nearest-Neighbor TSP: {t_tsp:.4f} ms")
    print("=" * 68)


def interactive_menu():
    datasets_dir = os.path.join(os.path.dirname(__file__), "datasets")
    print("\nWelcome to Mini-Courier Planner!")
    print("1. Run on Small Dataset (8 parcels, 6 nodes — shows full DP table)")
    print("2. Run on Medium Dataset (25 parcels, 12 nodes)")
    print("3. Exit")
    choice = input("Select an option (1/2/3): ").strip()

    if choice == "1":
        sort_key = input("Sort parcels by 'deadline' or 'priority' [default: deadline]: ").strip().lower()
        sort_key = sort_key if sort_key in ("deadline", "priority") else "deadline"
        run_planner(os.path.join(datasets_dir, "small_dataset.json"), sort_by=sort_key, show_dp=True)
    elif choice == "2":
        sort_key = input("Sort parcels by 'deadline' or 'priority' [default: deadline]: ").strip().lower()
        sort_key = sort_key if sort_key in ("deadline", "priority") else "deadline"
        run_planner(os.path.join(datasets_dir, "medium_dataset.json"), sort_by=sort_key, show_dp=False)
    else:
        print("Exiting Mini-Courier Planner.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mini-Courier Planner (DAA Capstone)")
    parser.add_argument("--dataset", type=str, help="Path to JSON dataset file")
    parser.add_argument(
        "--sort-by",
        type=str,
        choices=["deadline", "priority"],
        default="deadline",
        help="Sorting criterion for Merge Sort",
    )
    parser.add_argument("--no-dp-table", action="store_true", help="Hide DP table printout")
    args = parser.parse_args()

    if args.dataset:
        run_planner(args.dataset, sort_by=args.sort_by, show_dp=not args.no_dp_table)
    else:
        interactive_menu()
