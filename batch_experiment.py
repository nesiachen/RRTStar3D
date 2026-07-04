"""
Batch experiment: run N trials of Baseline vs Improved,
collect path length, node count, and runtime.
"""

import random
import math
import sys
import os

# Ensure we can import from the same directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rrt_star_3d import (
    RRTStar3D,
    generate_random_obstacles,
    check_environment_feasibility,
)

NUM_TRIALS = 10

num_obstacles = 12
start = [0, 0, 1]
goal = [10, 10, 8]
rand_area = [[-2, 13], [-2, 13], [0, 10]]
show_animation = False


def run_one(label, mode, obstacles, seed):
    random.seed(seed)
    patience_val = 150 if mode == "improved" else None
    planner = RRTStar3D(
        start=start, goal=goal,
        obstacle_list=obstacles,
        rand_area=rand_area,
        expand_dis=1.2, goal_connect_dist=3.0,
        path_resolution=0.3, goal_sample_rate=10,
        max_iter=1000, robot_radius=0.5,
        search_until_max_iter=True,
        patience=patience_val,
        mode=mode,
    )
    path = planner.planning(animation=show_animation)

    # Compute actual path length from waypoints
    path_length = 0.0
    if path and len(path) > 1:
        for i in range(len(path) - 1):
            dx = path[i][0] - path[i + 1][0]
            dy = path[i][1] - path[i + 1][1]
            dz = path[i][2] - path[i + 1][2]
            path_length += math.sqrt(dx * dx + dy * dy + dz * dz)

    return {
        "found": path is not None,
        "path_length": path_length,
        "path_cost": planner.cost_history[-1] if planner.cost_history else None,
        "nodes": len(planner.node_list),
        "time": planner.computation_time,
        "waypoints": len(path) if path else 0,
        "stop_reason": planner.stop_reason,
    }


def main():
    rows_bl = []
    rows_im = []

    for trial in range(1, NUM_TRIALS + 1):
        seed = random.randint(0, 999999)
        obstacles = generate_random_obstacles(
            rand_area, num_obstacles, start, goal,
            robot_radius=0.5, min_size=0.5, max_size=2.0,
            sphere_ratio=0.5,
        )
        check_environment_feasibility(start, goal, obstacles, robot_radius=0.5)

        print(f"\n{'='*55}")
        print(f"  TRIAL {trial}/{NUM_TRIALS}  (seed={seed})")
        print(f"{'='*55}")

        r_bl = run_one("  [BASELINE]", "baseline", obstacles, seed)
        r_im = run_one("  [IMPROVED]", "improved", obstacles, seed)

        print(f"    Baseline : path_len={r_bl['path_length']:.3f}  nodes={r_bl['nodes']}  time={r_bl['time']:.3f}s  found={r_bl['found']}")
        print(f"    Improved : path_len={r_im['path_length']:.3f}  nodes={r_im['nodes']}  time={r_im['time']:.3f}s  found={r_im['found']}")

        rows_bl.append(r_bl)
        rows_im.append(r_im)

    # Compute averages
    def avg(rows, key):
        vals = [r[key] for r in rows if r["found"]]
        return sum(vals) / len(vals) if vals else 0.0

    print(f"\n{'='*65}")
    print(f"  EXPERIMENT RESULTS — {NUM_TRIALS} trials")
    print(f"{'='*65}")
    print(f"  {'Metric':<25s} {'Baseline':<18s} {'Improved':<18s} {'Improvement':<15s}")
    print(f"  {'─'*70}")

    avg_len_bl = avg(rows_bl, "path_length")
    avg_len_im = avg(rows_im, "path_length")
    len_imp = ((avg_len_bl - avg_len_im) / avg_len_bl * 100) if avg_len_bl > 0 else 0
    print(f"  {'Avg Path Length':<25s} {avg_len_bl:<18.3f} {avg_len_im:<18.3f} {len_imp:<+14.1f}%")

    avg_nodes_bl = avg(rows_bl, "nodes")
    avg_nodes_im = avg(rows_im, "nodes")
    nodes_imp = ((avg_nodes_bl - avg_nodes_im) / avg_nodes_bl * 100) if avg_nodes_bl > 0 else 0
    print(f"  {'Avg Nodes Explored':<25s} {avg_nodes_bl:<18.1f} {avg_nodes_im:<18.1f} {nodes_imp:<+14.1f}%")

    avg_time_bl = avg(rows_bl, "time")
    avg_time_im = avg(rows_im, "time")
    time_imp = ((avg_time_bl - avg_time_im) / avg_time_bl * 100) if avg_time_bl > 0 else 0
    print(f"  {'Avg Runtime (s)':<25s} {avg_time_bl:<18.3f} {avg_time_im:<18.3f} {time_imp:<+14.1f}%")

    print(f"\n  {'─'*70}")
    print(f"  Detailed per-trial results:")
    for i in range(NUM_TRIALS):
        bl = rows_bl[i]; im = rows_im[i]
        print(f"  Trial {i+1:>2d}:  Baseline(len={bl['path_length']:.2f} nodes={bl['nodes']:>4d} time={bl['time']:.3f}s)"
              f"  |  Improved(len={im['path_length']:.2f} nodes={im['nodes']:>4d} time={im['time']:.3f}s)")


if __name__ == "__main__":
    main()
