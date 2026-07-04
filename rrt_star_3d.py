"""
3D RRT* Path Planning for Drone Navigation

Extended from 2D RRT* for quadrotor UAV 3D path planning.
- 3D sampling-based optimal planning
- Spherical obstacle collision detection
- 3D visualization with convergence metrics

Based on the 2D RRT* implementation by Atsushi Sakai (@Atsushi_twi)
"""

import math
import random
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import KDTree

show_animation = True


class Obstacle:
    def __init__(self, x, y, z, radius, shape="sphere", height=2.0):
        self.x = x
        self.y = y
        self.z = z
        self.radius = radius
        self.shape = shape
        self.height = height


class RRTStar3D:

    class Node:
        def __init__(self, x, y, z):
            self.x = x
            self.y = y
            self.z = z
            self.path_x = []
            self.path_y = []
            self.path_z = []
            self.parent = None
            self.cost = 0.0

    def __init__(self, start, goal, obstacle_list, rand_area,
                 expand_dis=2.0, path_resolution=0.5,
                 goal_sample_rate=20, max_iter=500,
                 connect_circle_dist=50.0,
                 search_until_max_iter=False,
                 robot_radius=0.5,
                 goal_connect_dist=None,
                 patience=None,
                 mode="improved"):
        self.start = self.Node(start[0], start[1], start[2])
        self.end = self.Node(goal[0], goal[1], goal[2])
        self.goal_node = self.Node(goal[0], goal[1], goal[2])

        self.min_rand_x = rand_area[0][0]
        self.max_rand_x = rand_area[0][1]
        self.min_rand_y = rand_area[1][0]
        self.max_rand_y = rand_area[1][1]
        self.min_rand_z = rand_area[2][0]
        self.max_rand_z = rand_area[2][1]

        self.obstacle_list = obstacle_list
        self.expand_dis = expand_dis
        self.path_resolution = path_resolution
        self.goal_sample_rate = goal_sample_rate
        self.max_iter = max_iter
        self.connect_circle_dist = connect_circle_dist
        self.search_until_max_iter = search_until_max_iter
        self.robot_radius = robot_radius
        self.goal_connect_dist = goal_connect_dist if goal_connect_dist is not None else expand_dis * 2
        self.patience = patience
        self.mode = mode

        self.node_list = []
        self.node_positions = np.array([[start[0], start[1], start[2]]])

        self.cost_history = []
        self.iter_with_path = []
        self.cost_over_time = []
        self.computation_time = 0.0
        self.best_path = None
        self.last_improvement_iter = 0

    def planning(self, animation=True):
        self.node_list = [self.start]
        self.node_positions = np.array([[self.start.x, self.start.y, self.start.z]])
        best_cost = float("inf")
        stop_reason = "max_iter"

        start_time = time.time()

        for i in range(self.max_iter):
            rnd = self.get_random_node()
            nearest_ind = self.get_nearest_node_index(rnd)
            cur_expand = self.get_adaptive_expand_dis(self.node_list[nearest_ind])
            new_node = self.steer(
                self.node_list[nearest_ind], rnd, cur_expand
            )

            if self.check_collision(
                new_node, self.obstacle_list, self.robot_radius
            ):
                near_inds = self.find_near_nodes(new_node)
                node_with_updated_parent = self.choose_parent(
                    new_node, near_inds
                )

                if node_with_updated_parent:
                    self.rewire(node_with_updated_parent, near_inds)
                    self.node_list.append(node_with_updated_parent)
                else:
                    new_node.cost = self.node_list[nearest_ind].cost + \
                        self.calc_euclidean_dist(
                            self.node_list[nearest_ind], new_node)
                    self.node_list.append(new_node)

                pos = np.array([[new_node.x, new_node.y, new_node.z]])
                self.node_positions = np.vstack([self.node_positions, pos])

                last_index = self.search_best_goal_node()
                if last_index is not None:
                    path_cost = self.calc_path_cost(last_index)
                    if path_cost < best_cost:
                        best_cost = path_cost
                        path = self.generate_final_course(last_index)
                        self.best_path = path
                        self.cost_history.append(best_cost)
                        self.iter_with_path.append(i)
                        self.last_improvement_iter = i
                        if self.mode == "improved":
                            self.prune_tree(best_cost)

                        if not self.search_until_max_iter:
                            stop_reason = "first_path"
                            break

            self.cost_over_time.append(
                best_cost if best_cost < float("inf") else 0.0
            )

            if self.mode == "improved" and self.patience is not None and best_cost < float("inf"):
                if i - self.last_improvement_iter >= self.patience:
                    stop_reason = "patience"
                    break

            if animation and i % 20 == 0:
                self.draw_graph(rnd)
                plt.pause(0.001)

            if i % 100 == 0:
                status = "inf" if best_cost == float("inf") else f"{best_cost:.2f}"
                print(f"  iter {i:4d}/{self.max_iter} | nodes: {len(self.node_list):4d} | best: {status}")

        last_index = self.search_best_goal_node()
        if last_index is not None:
            path_cost = self.calc_path_cost(last_index)
            if path_cost < best_cost:
                best_cost = path_cost
                self.best_path = self.generate_final_course(last_index)
                self.cost_history.append(best_cost)
                self.iter_with_path.append(i)
                self.cost_over_time[-1] = best_cost
                if self.mode == "improved":
                    self.prune_tree(best_cost)

        self.computation_time = time.time() - start_time
        self.stop_reason = stop_reason

        if animation:
            self.draw_graph()
            plt.pause(0.1)

        if self.best_path:
            print(f"[3D RRT*] Path found! Cost: {best_cost:.3f}")
            print(f"[3D RRT*] Nodes explored: {len(self.node_list)}")
            print(f"[3D RRT*] Computation time: {self.computation_time:.3f}s")
            print(f"[3D RRT*] Stop reason: {stop_reason}")
        else:
            print("[3D RRT*] No path found")

        return self.best_path

    def get_adaptive_expand_dis(self, from_node):
        if self.mode == "baseline":
            return self.expand_dis
        min_dist = float("inf")
        for obst in self.obstacle_list:
            if obst.shape == "sphere":
                d = math.sqrt(
                    (obst.x - from_node.x) ** 2
                    + (obst.y - from_node.y) ** 2
                    + (obst.z - from_node.z) ** 2
                ) - obst.radius
            elif obst.shape == "cylinder":
                dx = obst.x - from_node.x
                dy = obst.y - from_node.y
                dz = max(obst.z - from_node.z, from_node.z - (obst.z + obst.height), 0)
                d = math.sqrt(max(dx * dx + dy * dy - obst.radius * obst.radius, 0) + dz * dz)
            else:
                continue
            if d < min_dist:
                min_dist = d
        safe_dist = min_dist - self.robot_radius
        if safe_dist >= self.expand_dis:
            return self.expand_dis
        return max(safe_dist * 0.8, self.path_resolution * 2)

    def steer(self, from_node, to_node, extend_length=float("inf")):
        new_node = self.Node(from_node.x, from_node.y, from_node.z)
        d, _, _ = self.calc_distance_and_angle(new_node, to_node)

        new_node.path_x = [new_node.x]
        new_node.path_y = [new_node.y]
        new_node.path_z = [new_node.z]

        if extend_length > d:
            extend_length = d

        n_expand = math.floor(extend_length / self.path_resolution)
        if n_expand == 0:
            n_expand = 1

        dx = (to_node.x - from_node.x) / n_expand
        dy = (to_node.y - from_node.y) / n_expand
        dz = (to_node.z - from_node.z) / n_expand

        for _ in range(n_expand):
            new_node.x += dx
            new_node.y += dy
            new_node.z += dz
            new_node.path_x.append(new_node.x)
            new_node.path_y.append(new_node.y)
            new_node.path_z.append(new_node.z)

        d2, _, _ = self.calc_distance_and_angle(new_node, to_node)
        if d2 <= self.path_resolution:
            new_node.path_x.append(to_node.x)
            new_node.path_y.append(to_node.y)
            new_node.path_z.append(to_node.z)
            new_node.x = to_node.x
            new_node.y = to_node.y
            new_node.z = to_node.z

        new_node.parent = from_node
        return new_node

    def get_uniform_sample(self):
        return self.Node(
            random.uniform(self.min_rand_x, self.max_rand_x),
            random.uniform(self.min_rand_y, self.max_rand_y),
            random.uniform(self.min_rand_z, self.max_rand_z),
        )

    def get_informed_sample(self):
        c_best = self.cost_history[-1] if self.cost_history else float("inf")
        c_min = self.calc_dist_to_goal(self.start.x, self.start.y, self.start.z)

        if c_best >= float("inf") or c_best <= c_min * 1.01:
            return self.Node(self.end.x, self.end.y, self.end.z)

        a = c_best / 2.0
        b = math.sqrt(max(c_best * c_best - c_min * c_min, 0)) / 2.0

        r = random.random() ** (1.0 / 3.0)
        theta = random.random() * 2.0 * math.pi
        phi = math.acos(2.0 * random.random() - 1.0)

        x = r * math.sin(phi) * math.cos(theta) * a
        y = r * math.sin(phi) * math.sin(theta) * b
        z = r * math.cos(phi) * b

        sx = self.end.x - self.start.x
        sy = self.end.y - self.start.y
        sz = self.end.z - self.start.z
        s_norm = math.sqrt(sx * sx + sy * sy + sz * sz)
        if s_norm < 1e-10:
            return self.get_uniform_sample()
        sx /= s_norm
        sy /= s_norm
        sz /= s_norm

        a1 = np.array([sx, sy, sz])
        if abs(a1[0]) < 0.9:
            a2 = np.cross(a1, np.array([1.0, 0.0, 0.0]))
        else:
            a2 = np.cross(a1, np.array([0.0, 1.0, 0.0]))
        a2 = a2 / np.linalg.norm(a2)
        a3 = np.cross(a1, a2)
        R = np.column_stack([a1, a2, a3])

        p = R @ np.array([x, y, z])
        cx = (self.start.x + self.end.x) / 2.0
        cy = (self.start.y + self.end.y) / 2.0
        cz = (self.start.z + self.end.z) / 2.0
        px = max(self.min_rand_x, min(self.max_rand_x, p[0] + cx))
        py = max(self.min_rand_y, min(self.max_rand_y, p[1] + cy))
        pz = max(self.min_rand_z, min(self.max_rand_z, p[2] + cz))
        return self.Node(px, py, pz)

    def get_random_node(self):
        if self.mode == "baseline":
            return self.get_uniform_sample()
        if random.randint(0, 100) > self.goal_sample_rate:
            if self.best_path is not None:
                return self.get_informed_sample()
            return self.get_uniform_sample()
        else:
            return self.Node(
                self.end.x, self.end.y, self.end.z
            )

    def get_nearest_node_index(self, rnd_node):
        if self.mode == "baseline":
            dlist = [
                (n.x - rnd_node.x) ** 2 + (n.y - rnd_node.y) ** 2 + (n.z - rnd_node.z) ** 2
                for n in self.node_list
            ]
            return dlist.index(min(dlist))
        tree = KDTree(self.node_positions)
        _, idx = tree.query([rnd_node.x, rnd_node.y, rnd_node.z])
        return idx

    def calc_distance_and_angle(self, from_node, to_node):
        dx = to_node.x - from_node.x
        dy = to_node.y - from_node.y
        dz = to_node.z - from_node.z
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        theta = math.atan2(math.sqrt(dx * dx + dy * dy), dz) if d > 0 else 0
        phi = math.atan2(dy, dx) if d > 0 else 0
        return d, theta, phi

    def calc_dist_to_goal(self, x, y, z):
        return math.sqrt(
            (x - self.end.x) ** 2
            + (y - self.end.y) ** 2
            + (z - self.end.z) ** 2
        )

    def calc_path_cost(self, node_index):
        node = self.node_list[node_index]
        return node.cost + self.calc_dist_to_goal(
            node.x, node.y, node.z
        )

    @staticmethod
    def check_collision_point(px, py, pz, obst, robot_radius):
        if obst.shape == "sphere":
            dx = obst.x - px
            dy = obst.y - py
            dz = obst.z - pz
            return dx * dx + dy * dy + dz * dz <= (obst.radius + robot_radius) ** 2
        elif obst.shape == "cylinder":
            if pz < obst.z or pz > obst.z + obst.height:
                return False
            dx = obst.x - px
            dy = obst.y - py
            return dx * dx + dy * dy <= (obst.radius + robot_radius) ** 2
        return False

    @staticmethod
    def check_collision(node, obstacle_list, robot_radius):
        if node is None:
            return False
        for obst in obstacle_list:
            for (px, py, pz) in zip(
                node.path_x, node.path_y, node.path_z
            ):
                if RRTStar3D.check_collision_point(px, py, pz, obst, robot_radius):
                    return False
        return True

    def find_near_nodes(self, new_node):
        nnode = len(self.node_list) + 1
        r = self.connect_circle_dist * math.sqrt(
            math.log(nnode) / nnode
        )
        r = min(r, self.expand_dis)

        if self.mode == "baseline":
            return [
                i for i, n in enumerate(self.node_list)
                if (n.x - new_node.x) ** 2 + (n.y - new_node.y) ** 2 + (n.z - new_node.z) ** 2 <= r * r
            ]
        tree = KDTree(self.node_positions)
        return tree.query_ball_point(
            [new_node.x, new_node.y, new_node.z], r
        )

    def choose_parent(self, new_node, near_inds):
        if not near_inds:
            return None

        costs = []
        for i in near_inds:
            near_node = self.node_list[i]
            t_node = self.steer(near_node, new_node)
            if t_node and self.check_collision(
                t_node, self.obstacle_list, self.robot_radius
            ):
                costs.append(
                    near_node.cost
                    + self.calc_euclidean_dist(near_node, new_node)
                )
            else:
                costs.append(float("inf"))

        min_cost = min(costs)
        if min_cost == float("inf"):
            return None

        min_ind = near_inds[costs.index(min_cost)]
        new_node = self.steer(self.node_list[min_ind], new_node)
        new_node.cost = min_cost
        return new_node

    def rewire(self, new_node, near_inds):
        for i in near_inds:
            near_node = self.node_list[i]
            edge_node = self.steer(new_node, near_node)
            if not edge_node:
                continue

            edge_node.cost = new_node.cost + self.calc_euclidean_dist(
                new_node, near_node
            )

            no_collision = self.check_collision(
                edge_node, self.obstacle_list, self.robot_radius
            )
            improved_cost = near_node.cost > edge_node.cost

            if no_collision and improved_cost:
                for node in self.node_list:
                    if node.parent == self.node_list[i]:
                        node.parent = edge_node
                self.node_list[i] = edge_node
                self.propagate_cost_to_leaves(self.node_list[i])

    def propagate_cost_to_leaves(self, parent_node):
        for node in self.node_list:
            if node.parent == parent_node:
                node.cost = parent_node.cost + self.calc_euclidean_dist(
                    parent_node, node
                )
                self.propagate_cost_to_leaves(node)

    def prune_tree(self, best_cost):
        if best_cost >= float("inf") or len(self.node_list) <= 1:
            return

        best_nodes = set()
        if self.best_path is not None:
            for node in self.node_list:
                if node is self.start:
                    continue
                if node.cost + self.calc_dist_to_goal(
                    node.x, node.y, node.z
                ) <= best_cost:
                    best_nodes.add(id(node))

        children = {id(n): [] for n in self.node_list}
        for node in self.node_list:
            if node.parent is not None:
                pid = id(node.parent)
                if pid in children:
                    children[pid].append(node)

        def should_keep(node):
            if node is self.start:
                return True
            nid = id(node)
            if nid in best_nodes:
                return True
            return node.cost + self.calc_dist_to_goal(
                node.x, node.y, node.z
            ) < best_cost

        new_list = []

        def dfs(node):
            new_list.append(node)
            for child in children.get(id(node), []):
                if should_keep(child):
                    dfs(child)

        dfs(self.node_list[0])
        self.node_list = new_list
        self.node_positions = np.array(
            [[n.x, n.y, n.z] for n in self.node_list]
        )

    @staticmethod
    def calc_euclidean_dist(from_node, to_node):
        return math.sqrt(
            (from_node.x - to_node.x) ** 2
            + (from_node.y - to_node.y) ** 2
            + (from_node.z - to_node.z) ** 2
        )

    def search_best_goal_node(self):
        dist_to_goal_list = [
            self.calc_dist_to_goal(n.x, n.y, n.z)
            for n in self.node_list
        ]
        goal_inds = [
            i
            for i, d in enumerate(dist_to_goal_list)
            if d <= self.goal_connect_dist
        ]

        safe_goal_inds = []
        for goal_ind in goal_inds:
            t_node = self.steer(
                self.node_list[goal_ind], self.goal_node
            )
            if self.check_collision(
                t_node, self.obstacle_list, self.robot_radius
            ):
                safe_goal_inds.append(goal_ind)

        if not safe_goal_inds:
            return None

        safe_goal_costs = [
            self.node_list[i].cost
            + self.calc_dist_to_goal(
                self.node_list[i].x,
                self.node_list[i].y,
                self.node_list[i].z,
            )
            for i in safe_goal_inds
        ]

        min_cost = min(safe_goal_costs)
        for i, cost in zip(safe_goal_inds, safe_goal_costs):
            if cost == min_cost:
                return i
        return None

    def generate_final_course(self, goal_ind):
        path = [[self.end.x, self.end.y, self.end.z]]
        node = self.node_list[goal_ind]
        while node.parent is not None:
            path.append([node.x, node.y, node.z])
            for i in range(len(node.path_x) - 2, 0, -1):
                path.append([node.path_x[i], node.path_y[i], node.path_z[i]])
            node = node.parent
        path.append([node.x, node.y, node.z])
        return path

    def trace_closest_path(self):
        if len(self.node_list) < 2:
            return None
        closest = min(
            self.node_list[1:],
            key=lambda n: self.calc_dist_to_goal(n.x, n.y, n.z),
        )
        path = [[closest.x, closest.y, closest.z]]
        node = closest
        while node.parent is not None:
            for i in range(len(node.path_x) - 2, 0, -1):
                path.append([node.path_x[i], node.path_y[i], node.path_z[i]])
            node = node.parent
            path.append([node.x, node.y, node.z])
        path.reverse()
        return path

    def draw_graph(self, rnd=None):
        plt.clf()
        ax = plt.gcf().add_subplot(111, projection="3d")

        plt.gcf().canvas.mpl_connect(
            "key_release_event",
            lambda event: [
                exit(0) if event.key == "escape" else None
            ],
        )

        if rnd is not None:
            ax.plot(
                [rnd.x], [rnd.y], [rnd.z],
                "^k", markersize=4, alpha=0.5
            )

        for node in self.node_list:
            if node.parent:
                ax.plot(
                    node.path_x, node.path_y, node.path_z,
                    "-g", linewidth=0.5, alpha=0.4,
                )

        for obst in self.obstacle_list:
            self.plot_obstacle(ax, obst, alpha=0.2)

        ax.plot(
            [self.start.x], [self.start.y], [self.start.z],
            "xr", markersize=10, label="Start",
        )
        ax.plot(
            [self.end.x], [self.end.y], [self.end.z],
            "xg", markersize=10, label="Goal",
        )

        if self.best_path:
            path = self.best_path
            xs = [p[0] for p in path]
            ys = [p[1] for p in path]
            zs = [p[2] for p in path]
            ax.plot(xs, ys, zs, "-r", linewidth=2.5, label="Path")
        else:
            cpath = self.trace_closest_path()
            if cpath:
                xs = [p[0] for p in cpath]
                ys = [p[1] for p in cpath]
                zs = [p[2] for p in cpath]
                ax.plot(xs, ys, zs, "-", color="orange", linewidth=1.5,
                        alpha=0.7, label="Exploring...")

        ax.set_xlim(self.min_rand_x, self.max_rand_x)
        ax.set_ylim(self.min_rand_y, self.max_rand_y)
        ax.set_zlim(self.min_rand_z, self.max_rand_z)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title("3D RRT* Path Planning")
        ax.legend(loc="upper left")
        plt.grid(True)
        plt.pause(0.001)

    @staticmethod
    def plot_obstacle(ax, obst, alpha=0.3):
        if obst.shape == "sphere":
            u = np.linspace(0, 2 * np.pi, 15)
            v = np.linspace(0, np.pi, 15)
            xs = obst.x + obst.radius * np.outer(np.cos(u), np.sin(v))
            ys = obst.y + obst.radius * np.outer(np.sin(u), np.sin(v))
            zs = obst.z + obst.radius * np.outer(np.ones(np.size(u)), np.cos(v))
            ax.plot_surface(xs, ys, zs, color="b", alpha=alpha,
                            linewidth=0, antialiased=True)
        elif obst.shape == "cylinder":
            u = np.linspace(0, 2 * np.pi, 20)
            z = np.linspace(obst.z, obst.z + obst.height, 10)
            u, z = np.meshgrid(u, z)
            x = obst.x + obst.radius * np.cos(u)
            y = obst.y + obst.radius * np.sin(u)
            ax.plot_surface(x, y, z, color="b", alpha=alpha,
                            linewidth=0, antialiased=True)

    def plot_metrics(self):
        if not self.cost_over_time:
            print("No metrics to plot")
            return

        plt.figure("Metrics", figsize=(14, 6))

        plt.subplot(1, 2, 1)
        iters = list(range(len(self.cost_over_time)))
        plt.plot(iters, self.cost_over_time,
                 "b-", linewidth=1.5, label="Best cost")
        if self.cost_history:
            plt.plot(self.iter_with_path, self.cost_history,
                     "ro", markersize=5, label="Improvement")
        plt.xlabel("Iteration")
        plt.ylabel("Path Cost")
        plt.title("Cost Convergence Over Iterations")
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        final_cost = self.cost_history[-1] if self.cost_history else 0
        first_cost = self.cost_history[0] if self.cost_history else 0
        improvement = ((first_cost - final_cost) / first_cost * 100) if first_cost > 0 else 0
        stats = (
            f"Path Found:                {'Yes' if self.best_path else 'No'}\n"
            f"First Path Cost:           {first_cost:.2f}\n"
            f"Final Path Cost:           {final_cost:.2f}\n"
            f"Cost Improvement:          {improvement:.1f}%\n"
            f"Improvements Found:        {len(self.cost_history)}\n"
            f"Nodes Explored:            {len(self.node_list)}\n"
            f"Computation Time:          {self.computation_time:.3f}s\n"
            f"Path Waypoints:            {len(self.best_path) if self.best_path else 0}"
        )
        plt.text(
            0.1, 0.5, stats, fontsize=12,
            verticalalignment="center",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )
        plt.axis("off")
        plt.title("Performance Statistics")

        plt.tight_layout()
        plt.show()


def generate_random_obstacles(rand_area, num_obstacles, start, goal,
                               robot_radius=0.5, min_size=0.5, max_size=2.0,
                               sphere_ratio=0.5):
    obstacles = []
    margin = robot_radius + max_size + 0.3
    for _ in range(num_obstacles):
        for attempt in range(50):
            x = random.uniform(rand_area[0][0] + 1, rand_area[0][1] - 1)
            y = random.uniform(rand_area[1][0] + 1, rand_area[1][1] - 1)
            z = random.uniform(rand_area[2][0] + 1, rand_area[2][1] - 1)
            size = random.uniform(min_size, max_size)

            shape = "sphere" if random.random() < sphere_ratio else "cylinder"
            height = random.uniform(2.0, 5.0) if shape == "cylinder" else 0

            if shape == "sphere":
                sd = math.sqrt((x - start[0])**2 + (y - start[1])**2 + (z - start[2])**2)
            else:
                sd = math.sqrt((x - start[0])**2 + (y - start[1])**2)
            if sd <= size + margin:
                continue

            if shape == "sphere":
                gd = math.sqrt((x - goal[0])**2 + (y - goal[1])**2 + (z - goal[2])**2)
            else:
                gd = math.sqrt((x - goal[0])**2 + (y - goal[1])**2)
            if gd <= size + margin:
                continue

            too_close = False
            for o in obstacles:
                dd = math.sqrt((x - o.x)**2 + (y - o.y)**2 + (z - o.z)**2)
                if dd <= size + o.radius + 0.5:
                    too_close = True
                    break
            if not too_close:
                obstacles.append(Obstacle(x, y, z, size, shape, height))
                break
    return obstacles


def check_environment_feasibility(start, goal, obstacle_list, robot_radius=0.5):
    issues = []
    for label, pos in [("Start", start), ("Goal", goal)]:
        for obst in obstacle_list:
            if obst.shape == "sphere":
                d = math.sqrt(
                    (obst.x - pos[0])**2 + (obst.y - pos[1])**2 + (obst.z - pos[2])**2
                )
                if d <= obst.radius + robot_radius:
                    issues.append(f"  {label} inside sphere at ({obst.x:.1f},{obst.y:.1f},{obst.z:.1f})")
            elif obst.shape == "cylinder":
                dx = obst.x - pos[0]
                dy = obst.y - pos[1]
                if obst.z <= pos[2] <= obst.z + obst.height:
                    if math.sqrt(dx*dx + dy*dy) <= obst.radius + robot_radius:
                        issues.append(f"  {label} inside cylinder at ({obst.x:.1f},{obst.y:.1f})")
    if issues:
        print("  Feasibility WARNING:")
        for issue in issues:
            print(issue)
        return False
    print("  Environment feasible: start and goal are clear of obstacles")
    return True


def main():
    num_obstacles = 12
    start = [0, 0, 1]
    goal = [10, 10, 8]
    rand_area = [[-2, 13], [-2, 13], [0, 10]]

    def run_one(label, mode, obstacles, seed):
        random.seed(seed)
        print(f"\n{'='*55}")
        print(f"  {label}")
        print(f"{'='*55}")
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
        return {
            "found": path is not None,
            "waypoints": len(path) if path else 0,
            "nodes": len(planner.node_list),
            "time": planner.computation_time,
            "stop_reason": planner.stop_reason,
            "cost_first": planner.cost_history[0] if planner.cost_history else None,
            "cost_final": planner.cost_history[-1] if planner.cost_history else None,
            "n_improve": len(planner.cost_history),
            "costs": planner.cost_history[:],
        }

    seed = random.randint(0, 999999)
    obstacles = generate_random_obstacles(
        rand_area, num_obstacles, start, goal,
        robot_radius=0.5, min_size=0.5, max_size=2.0,
        sphere_ratio=0.5,
    )
    shapes = [o.shape for o in obstacles]
    n_sph = shapes.count("sphere")
    n_cyl = shapes.count("cylinder")
    print("3D RRT* — Baseline vs Improved (same scene)")
    print(f"  {len(obstacles)} obstacles ({n_sph} spheres, {n_cyl} cylinders)")
    check_environment_feasibility(start, goal, obstacles, robot_radius=0.5)

    r_bl = run_one("BASELINE  — no optimizations", "baseline", obstacles, seed)
    r_im = run_one("IMPROVED  — pruning + informed + adaptive + kdtree", "improved", obstacles, seed)

    print(f"\n{'='*55}")
    print("  COMPARISON")
    print(f"{'='*55}")
    print(f"  {'':20s} {'Baseline':>12s} {'Improved':>12s}")
    print(f"  {'─'*44}")
    print(f"  {'Nodes explored':20s} {r_bl['nodes']:>12d} {r_im['nodes']:>12d}")
    print(f"  {'Time (s)':20s} {r_bl['time']:>12.3f} {r_im['time']:>12.3f}")
    print(f"  {'Stop reason':20s} {r_bl['stop_reason']:>12s} {r_im['stop_reason']:>12s}")
    bf = r_bl["cost_first"] or 0
    imf = r_im["cost_first"] or 0
    print(f"  {'First cost':20s} {bf:>12.3f} {imf:>12.3f}")
    bf2 = r_bl["cost_final"] or 0
    imf2 = r_im["cost_final"] or 0
    print(f"  {'Final cost':20s} {bf2:>12.3f} {imf2:>12.3f}")
    print(f"  {'Improvements':20s} {r_bl['n_improve']:>12d} {r_im['n_improve']:>12d}")
    bl_str = " → ".join(f"{c:.2f}" for c in r_bl["costs"])
    im_str = " → ".join(f"{c:.2f}" for c in r_im["costs"])
    print(f"  {'Cost evolution':>33s}")
    print(f"    Baseline:  {bl_str}")
    print(f"    Improved:  {im_str}")

    if show_animation:
        print("\nClose the plot window to exit.")
        plt.show(block=True)


if __name__ == "__main__":
    main()
