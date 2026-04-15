"""
PathFinder AI: An Autonomous Career Trajectory & Skill-Mapping System
=======================================================================
A complete AI project demonstrating:
  - DAG-based Skill Trees (networkx)
  - Search Algorithms: BFS, DFS, A*
  - Forward & Backward Chaining (Rule-based inference)
  - Bayesian-style Placement Prediction
  - HMM-style Learning Progress Tracking
  - NLP-based Career Mentor Bot (intent + entity extraction)

Author: PathFinder AI Team
Level: Final Year / Mini-Project
"""

import networkx as nx
import json
import heapq
import re
import math
import random
import csv
import os
from collections import deque, defaultdict

# ─────────────────────────────────────────────────────────────────────────────
# 4.1  SKILL TREE & STATE-SPACE REPRESENTATION
# ─────────────────────────────────────────────────────────────────────────────

def load_skill_graph():
    """
    Build and return a NetworkX DiGraph representing the career skill tree.

    Nodes  – Skills and Role milestones.
    Edges  – Directed from prerequisite → next skill, with attributes:
             time_cost  : weeks needed
             difficulty : 1 (easy) → 5 (very hard)
    """
    G = nx.DiGraph()

    # ── Nodes ──────────────────────────────────────────────────────────────
    skills = [
        # Foundation
        ("Zero Knowledge",          {"category": "foundation", "role": "all"}),
        ("Intro to Programming",    {"category": "foundation", "role": "all"}),
        ("Python Basics",           {"category": "foundation", "role": "all"}),
        ("OOP in Python",           {"category": "foundation", "role": "all"}),
        ("Data Structures & Algo",  {"category": "core_cs",   "role": "all"}),
        ("Git & Version Control",   {"category": "tool",      "role": "all"}),

        # Data / Analytics path
        ("SQL Basics",              {"category": "data",      "role": "data_analyst"}),
        ("Pandas",                  {"category": "data",      "role": "data_analyst"}),
        ("Data Visualization",      {"category": "data",      "role": "data_analyst"}),
        ("Statistics & Prob",       {"category": "math",      "role": "data_analyst"}),

        # ML Engineering path
        ("Linear Algebra",          {"category": "math",      "role": "ml_engineer"}),
        ("Machine Learning",        {"category": "ml",        "role": "ml_engineer"}),
        ("Deep Learning",           {"category": "ml",        "role": "ml_engineer"}),
        ("Model Deployment",        {"category": "ml",        "role": "ml_engineer"}),

        # Full Stack path
        ("HTML",                    {"category": "web",       "role": "fullstack"}),
        ("CSS",                     {"category": "web",       "role": "fullstack"}),
        ("JavaScript",              {"category": "web",       "role": "fullstack"}),
        ("React",                   {"category": "web",       "role": "fullstack"}),
        ("Node.js & REST APIs",     {"category": "backend",   "role": "fullstack"}),
        ("Databases (SQL+NoSQL)",   {"category": "backend",   "role": "fullstack"}),

        # Cyber Security path
        ("Networking Basics",       {"category": "security",  "role": "cybersec"}),
        ("Linux & CLI",             {"category": "security",  "role": "cybersec"}),
        ("Ethical Hacking Basics",  {"category": "security",  "role": "cybersec"}),
        ("Cryptography",            {"category": "security",  "role": "cybersec"}),

        # Role milestone nodes
        ("Data Analyst Role",       {"category": "role",      "role": "data_analyst"}),
        ("ML Engineer Role",        {"category": "role",      "role": "ml_engineer"}),
        ("Full Stack Dev Role",     {"category": "role",      "role": "fullstack"}),
        ("Cyber Security Analyst",  {"category": "role",      "role": "cybersec"}),
    ]

    for name, attrs in skills:
        G.add_node(name, **attrs)

    # ── Edges (prereq → skill, with time_cost in weeks and difficulty 1-5) ─
    edges = [
        # Foundation chain
        ("Zero Knowledge",         "Intro to Programming",   {"time_cost": 2,  "difficulty": 1}),
        ("Intro to Programming",   "Python Basics",          {"time_cost": 4,  "difficulty": 2}),
        ("Python Basics",          "OOP in Python",          {"time_cost": 3,  "difficulty": 3}),
        ("OOP in Python",          "Data Structures & Algo", {"time_cost": 6,  "difficulty": 4}),
        ("Python Basics",          "Git & Version Control",  {"time_cost": 1,  "difficulty": 1}),

        # Data Analyst path
        ("Python Basics",          "SQL Basics",             {"time_cost": 3,  "difficulty": 2}),
        ("Python Basics",          "Pandas",                 {"time_cost": 3,  "difficulty": 2}),
        ("Pandas",                 "Data Visualization",     {"time_cost": 2,  "difficulty": 2}),
        ("Python Basics",          "Statistics & Prob",      {"time_cost": 4,  "difficulty": 3}),
        ("SQL Basics",             "Data Analyst Role",      {"time_cost": 1,  "difficulty": 1}),
        ("Data Visualization",     "Data Analyst Role",      {"time_cost": 1,  "difficulty": 1}),
        ("Statistics & Prob",      "Data Analyst Role",      {"time_cost": 1,  "difficulty": 1}),

        # ML Engineer path
        ("Statistics & Prob",      "Linear Algebra",         {"time_cost": 4,  "difficulty": 4}),
        ("OOP in Python",          "Machine Learning",       {"time_cost": 8,  "difficulty": 4}),
        ("Linear Algebra",         "Machine Learning",       {"time_cost": 1,  "difficulty": 1}),
        ("Machine Learning",       "Deep Learning",          {"time_cost": 8,  "difficulty": 5}),
        ("Deep Learning",          "Model Deployment",       {"time_cost": 4,  "difficulty": 3}),
        ("Model Deployment",       "ML Engineer Role",       {"time_cost": 1,  "difficulty": 1}),

        # Full Stack path
        ("Zero Knowledge",         "HTML",                   {"time_cost": 2,  "difficulty": 1}),
        ("HTML",                   "CSS",                    {"time_cost": 2,  "difficulty": 1}),
        ("CSS",                    "JavaScript",             {"time_cost": 6,  "difficulty": 3}),
        ("JavaScript",             "React",                  {"time_cost": 6,  "difficulty": 3}),
        ("Python Basics",          "Node.js & REST APIs",    {"time_cost": 5,  "difficulty": 3}),
        ("SQL Basics",             "Databases (SQL+NoSQL)",  {"time_cost": 3,  "difficulty": 2}),
        ("React",                  "Full Stack Dev Role",    {"time_cost": 1,  "difficulty": 1}),
        ("Node.js & REST APIs",    "Full Stack Dev Role",    {"time_cost": 1,  "difficulty": 1}),
        ("Databases (SQL+NoSQL)",  "Full Stack Dev Role",    {"time_cost": 1,  "difficulty": 1}),

        # Cyber Security path
        ("Zero Knowledge",         "Networking Basics",      {"time_cost": 3,  "difficulty": 2}),
        ("Networking Basics",      "Linux & CLI",            {"time_cost": 3,  "difficulty": 2}),
        ("Linux & CLI",            "Ethical Hacking Basics", {"time_cost": 6,  "difficulty": 4}),
        ("Linux & CLI",            "Cryptography",           {"time_cost": 5,  "difficulty": 4}),
        ("Ethical Hacking Basics", "Cyber Security Analyst", {"time_cost": 1,  "difficulty": 1}),
        ("Cryptography",           "Cyber Security Analyst", {"time_cost": 1,  "difficulty": 1}),
    ]

    for src, dst, attrs in edges:
        G.add_edge(src, dst, **attrs)

    return G


def visualize_skill_graph(G, output_path="output/skill_graph.png"):
    """Draw the DAG skill tree and save to PNG using matplotlib + networkx."""
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    os.makedirs("output", exist_ok=True)

    # Color nodes by category
    color_map = {
        "foundation": "#4A90D9",
        "core_cs":    "#7B68EE",
        "tool":       "#20B2AA",
        "data":       "#32CD32",
        "math":       "#FF8C00",
        "ml":         "#FF6347",
        "web":        "#DA70D6",
        "backend":    "#BA55D3",
        "security":   "#CD853F",
        "role":       "#FFD700",
    }

    node_colors = [color_map.get(G.nodes[n].get("category", "foundation"), "#AAAAAA") for n in G.nodes]

    # Use hierarchical layout
    try:
        pos = nx.drawing.nx_agraph.graphviz_layout(G, prog="dot")
    except Exception:
        # Fallback: topological generation layout
        pos = _topo_layout(G)

    fig, ax = plt.subplots(figsize=(20, 14))
    fig.patch.set_facecolor("#f0f4f8")
    ax.set_facecolor("#f0f4f8")

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=1400,
                           alpha=0.95, ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color="#2d3748", arrows=True,
                           arrowsize=18, width=1.5,
                           connectionstyle="arc3,rad=0.05", ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=6.5, font_color="white",
                            font_weight="bold", ax=ax)

    # Edge labels (time_cost only for readability)
    edge_labels = {(u, v): f"{d['time_cost']}w" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                             font_size=5.5, font_color="#2d3748", ax=ax)

    # Legend
    legend_patches = [mpatches.Patch(color=c, label=k) for k, c in color_map.items()]
    ax.legend(handles=legend_patches, loc="upper left", fontsize=7,
              facecolor="#1A2030", edgecolor="#334455", labelcolor="white")

    ax.set_title("PathFinder AI – Skill & Career DAG", color="#1a202c",
                 fontsize=16, fontweight="bold", pad=15)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    return output_path


def _topo_layout(G):
    """Fallback hierarchical layout using topological generation levels."""
    levels = {}
    for gen_idx, generation in enumerate(nx.topological_generations(G)):
        for node in generation:
            levels[node] = gen_idx

    # Group nodes by level, spread horizontally
    level_counts = defaultdict(int)
    level_positions = defaultdict(int)
    for node in G.nodes:
        level_counts[levels[node]] += 1

    pos = {}
    level_x = defaultdict(int)
    for node in list(nx.topological_sort(G)):
        lv = levels[node]
        count = level_counts[lv]
        idx = level_x[lv]
        pos[node] = (idx - count / 2.0, -lv * 2)
        level_x[lv] += 1
    return pos


def export_skill_tree_csv(G, output_path="output/skill_tree.csv"):
    """Export edge list of the skill graph to CSV for inspection."""
    os.makedirs("output", exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "target", "time_cost_weeks", "difficulty_1_5"])
        for u, v, d in G.edges(data=True):
            writer.writerow([u, v, d["time_cost"], d["difficulty"]])
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# 4.2  SEARCH ALGORITHMS: BFS, DFS, A*
# ─────────────────────────────────────────────────────────────────────────────

def bfs_shortest_prereq_path(graph, start_skill, target_skill):
    """
    BFS (Breadth-First Search) – Find shortest prerequisite chain.

    BFS explores the graph level by level (all neighbours of depth k before
    going to depth k+1). This guarantees the fewest number of intermediate
    skills between start and target.

    Returns: list of node names from start → target, or [] if no path.
    """
    if start_skill == target_skill:
        return [start_skill]

    visited = {start_skill}
    queue = deque([[start_skill]])  # queue of paths

    while queue:
        path = queue.popleft()
        current = path[-1]

        for neighbor in graph.successors(current):
            if neighbor == target_skill:
                return path + [neighbor]
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(path + [neighbor])

    return []  # no path found


def dfs_explore_specialization(graph, root_skill):
    """
    DFS (Depth-First Search) – Explore all skills reachable from a root.

    DFS dives deep into one branch before backtracking. Useful for showing
    everything you CAN reach from a starting point (specialization tree).

    Returns: list of reachable nodes in DFS visit order.
    """
    visited = []
    visited_set = set()
    stack = [root_skill]

    while stack:
        node = stack.pop()
        if node not in visited_set:
            visited_set.add(node)
            visited.append(node)
            # Push successors (reverse so first successor is explored first)
            for neighbor in reversed(list(graph.successors(node))):
                if neighbor not in visited_set:
                    stack.append(neighbor)

    return visited


def a_star_career_path(graph, start_skill, goal_role):
    """
    A* Search – Find the optimal (lowest combined cost) path.

    A* uses a priority queue ordered by f(n) = g(n) + h(n):
      g(n) = accumulated cost from start (time_cost + difficulty)
      h(n) = heuristic: estimated remaining cost to goal

    This gives the "best" learning path balancing time and effort.

    Returns: (path_list, total_effort) or ([], 0) if unreachable.
    """
    if start_skill == goal_role:
        return [start_skill], 0

    def heuristic(node):
        """
        Admissible heuristic: minimum single-edge cost from node toward goal.
        We underestimate (never overestimate) to keep A* optimal.
        """
        if node == goal_role:
            return 0
        # Check if goal is reachable from node at all
        try:
            # Shortest path length by edge count
            length = nx.shortest_path_length(graph, node, goal_role)
            return length * 1  # under-estimate: assume min cost=1 per step
        except nx.NetworkXNoPath:
            return float("inf")
        except nx.NodeNotFound:
            return float("inf")

    # Priority queue: (f_cost, g_cost, current_node, path)
    open_heap = [(0 + heuristic(start_skill), 0, start_skill, [start_skill])]
    best_g = {start_skill: 0}

    while open_heap:
        f, g, current, path = heapq.heappop(open_heap)

        if current == goal_role:
            return path, round(g, 2)

        # Prune if we've found a better route already
        if g > best_g.get(current, float("inf")):
            continue

        for neighbor in graph.successors(current):
            edge = graph[current][neighbor]
            edge_cost = edge["time_cost"] + edge["difficulty"]
            new_g = g + edge_cost

            if new_g < best_g.get(neighbor, float("inf")):
                best_g[neighbor] = new_g
                h = heuristic(neighbor)
                if h < float("inf"):
                    heapq.heappush(open_heap, (new_g + h, new_g, neighbor, path + [neighbor]))

    return [], 0  # no path


# ─────────────────────────────────────────────────────────────────────────────
# 4.3  FORWARD CHAINING – SKILL VALIDATION / UNLOCKING
# ─────────────────────────────────────────────────────────────────────────────

# Rule base: each rule has 'conditions' (all must be in student_skills) and
# 'unlock' (what gets unlocked when the conditions are met).
FORWARD_CHAINING_RULES = [
    {
        "id": "R1",
        "conditions": {"Python Basics", "SQL Basics"},
        "unlock": "Data Analyst Track",
        "message": "✅ You know Python & SQL – Data Analyst track is UNLOCKED!"
    },
    {
        "id": "R2",
        "conditions": {"HTML", "CSS", "JavaScript"},
        "unlock": "Frontend Developer Track",
        "message": "✅ HTML + CSS + JS mastered – Frontend Developer track UNLOCKED!"
    },
    {
        "id": "R3",
        "conditions": {"Machine Learning", "Deep Learning"},
        "unlock": "ML Engineer Track",
        "message": "✅ ML + DL skills detected – ML Engineer track UNLOCKED!"
    },
    {
        "id": "R4",
        "conditions": {"Networking Basics", "Linux & CLI"},
        "unlock": "Cyber Security Track",
        "message": "✅ Networking + Linux – Cyber Security track UNLOCKED!"
    },
    {
        "id": "R5",
        "conditions": {"React", "Node.js & REST APIs", "Databases (SQL+NoSQL)"},
        "unlock": "Full Stack Developer Track",
        "message": "✅ React + Node + DB – Full Stack Developer track UNLOCKED!"
    },
    {
        "id": "R6",
        "conditions": {"Data Structures & Algo", "Python Basics"},
        "unlock": "Competitive Programming Ready",
        "message": "✅ DSA + Python – you're ready for competitive programming!"
    },
]


def forward_chaining_unlock_tracks(student_skills, rules=None):
    """
    Forward chaining: apply rules repeatedly until no new unlocks occur.

    How it works:
      1. Start with the student's known skills (the 'working memory').
      2. Check every rule: if ALL conditions are satisfied, fire the rule.
      3. Add the unlocked item to working memory.
      4. Repeat until stable (no new firings this pass).

    Returns: dict with 'unlocked' list and 'messages' list.
    """
    rules = rules or FORWARD_CHAINING_RULES
    working_memory = set(student_skills)
    unlocked = []
    messages = []
    fired_rules = set()

    changed = True
    while changed:
        changed = False
        for rule in rules:
            if rule["id"] not in fired_rules:
                if rule["conditions"].issubset(working_memory):
                    # Rule fires!
                    working_memory.add(rule["unlock"])
                    unlocked.append(rule["unlock"])
                    messages.append(rule["message"])
                    fired_rules.add(rule["id"])
                    changed = True  # something new was added, keep going

    if not unlocked:
        messages.append("ℹ️  No tracks unlocked yet. Keep learning!")

    return {"unlocked": unlocked, "messages": messages}


# ─────────────────────────────────────────────────────────────────────────────
# 4.4  BACKWARD CHAINING – ELIGIBILITY & GAP ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

# Goal requirements: each goal lists what a student must have to be eligible.
BACKWARD_CHAINING_GOALS = {
    "Google Internship": {
        "gpa_min": 8.0,
        "required_skills": ["Data Structures & Algo", "Python Basics"],
        "required_badges": ["Competitive Programming Badge"],
        "description": "Google SWE Internship"
    },
    "Amazon SDE Internship": {
        "gpa_min": 7.5,
        "required_skills": ["Data Structures & Algo", "OOP in Python"],
        "required_badges": [],
        "description": "Amazon Software Development Engineer Internship"
    },
    "Data Science Job": {
        "gpa_min": 7.0,
        "required_skills": ["Python Basics", "Pandas", "Machine Learning", "Statistics & Prob"],
        "required_badges": ["Kaggle Participation"],
        "description": "Entry-level Data Science Position"
    },
    "Full Stack Developer Job": {
        "gpa_min": 6.5,
        "required_skills": ["React", "Node.js & REST APIs", "Databases (SQL+NoSQL)"],
        "required_badges": [],
        "description": "Full Stack Web Developer Position"
    },
}


def backward_chaining_check_eligibility(goal, student_profile):
    """
    Backward chaining: start from the GOAL and work backward to check if
    each prerequisite condition is met.

    Unlike forward chaining (data → rules → conclusions), backward chaining
    starts with the conclusion and asks "what do I need to prove this?"

    Args:
        goal           : string, e.g. "Google Internship"
        student_profile: dict with keys:
                         'skills'  (list), 'gpa' (float), 'badges' (list)

    Returns: dict with 'eligible', 'missing', 'explanation'.
    """
    if goal not in BACKWARD_CHAINING_GOALS:
        return {
            "eligible": False,
            "missing": ["Unknown goal"],
            "explanation": f"Goal '{goal}' not found in rule base."
        }

    requirements = BACKWARD_CHAINING_GOALS[goal]
    missing = []
    checks = []

    # ── Check GPA ────────────────────────────────────────────────────────
    student_gpa = student_profile.get("gpa", 0.0)
    gpa_ok = student_gpa >= requirements["gpa_min"]
    checks.append(f"GPA ≥ {requirements['gpa_min']}: {'✅' if gpa_ok else '❌'} (yours: {student_gpa})")
    if not gpa_ok:
        missing.append(f"GPA ≥ {requirements['gpa_min']} (current: {student_gpa})")

    # ── Check required skills ─────────────────────────────────────────────
    student_skills = set(student_profile.get("skills", []))
    for skill in requirements["required_skills"]:
        has_it = skill in student_skills
        checks.append(f"Skill '{skill}': {'✅' if has_it else '❌'}")
        if not has_it:
            missing.append(f"Skill: {skill}")

    # ── Check required badges ─────────────────────────────────────────────
    student_badges = set(student_profile.get("badges", []))
    for badge in requirements["required_badges"]:
        has_it = badge in student_badges
        checks.append(f"Badge '{badge}': {'✅' if has_it else '❌'}")
        if not has_it:
            missing.append(f"Badge: {badge}")

    eligible = len(missing) == 0
    explanation = (
        f"{'🎉 ELIGIBLE' if eligible else '🚫 NOT ELIGIBLE'} for {requirements['description']}\n\n"
        + "\n".join(checks)
    )
    if missing:
        explanation += "\n\n📋 Missing requirements:\n" + "\n".join(f"  • {m}" for m in missing)

    return {"eligible": eligible, "missing": missing, "explanation": explanation}


# ─────────────────────────────────────────────────────────────────────────────
# 4.5  PARTIAL-ORDER PLANNING – PROJECT ASSEMBLY
# ─────────────────────────────────────────────────────────────────────────────

def partial_order_plan(tasks, prerequisites):
    """
    Partial-Order Planning: produce a valid linear ordering of tasks that
    respects all ordering constraints, while leaving truly parallel tasks
    flexible (we linearize one valid ordering using topological sort).

    How it works:
      Build a dependency graph from the prerequisites dict.
      Use Kahn's algorithm (topological sort) to get a valid linear schedule.

    Args:
        tasks        : list of task names
        prerequisites: dict {task: [list_of_tasks_that_must_come_before]}

    Returns:
        dict with 'ordered_plan' (list), 'parallel_groups' (list of sets),
        and 'explanation' string.
    """
    # Build adjacency for topological sort
    in_degree = {t: 0 for t in tasks}
    adj = defaultdict(list)

    for task, prereqs in prerequisites.items():
        for p in prereqs:
            adj[p].append(task)
            in_degree[task] += 1

    # Kahn's BFS-based topological sort
    queue = deque([t for t in tasks if in_degree[t] == 0])
    ordered = []
    parallel_groups = []

    while queue:
        # All currently unblocked tasks can run in parallel
        current_group = list(queue)
        parallel_groups.append(set(current_group))
        next_queue = deque()

        for t in current_group:
            ordered.append(t)
            for neighbor in adj[t]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    next_queue.append(neighbor)
        queue = next_queue

    if len(ordered) < len(tasks):
        # Cycle detected – not a valid partial order
        return {
            "ordered_plan": [],
            "parallel_groups": [],
            "explanation": "⚠️  Cycle detected in task prerequisites! Cannot produce a valid plan."
        }

    explanation_lines = ["📋 Valid linear execution plan:"]
    for i, step in enumerate(ordered, 1):
        prereqs_for_step = prerequisites.get(step, [])
        note = f" (after: {', '.join(prereqs_for_step)})" if prereqs_for_step else " (can start immediately)"
        explanation_lines.append(f"  Step {i}: {step}{note}")

    explanation_lines.append("\n🔀 Parallel opportunity groups (tasks within a group can run simultaneously):")
    for idx, group in enumerate(parallel_groups, 1):
        explanation_lines.append(f"  Group {idx}: {{{', '.join(sorted(group))}}}")

    return {
        "ordered_plan": ordered,
        "parallel_groups": parallel_groups,
        "explanation": "\n".join(explanation_lines)
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4.6  BAYESIAN-STYLE PLACEMENT PREDICTION
# ─────────────────────────────────────────────────────────────────────────────

# Simplified conditional probability tables (CPTs).
# P(Placement=Yes | Skills_Level, GPA_Level, Projects_Count)
# Values are made-up but directionally realistic.
PLACEMENT_CPT = {
    # (skills_level, gpa_level, projects) → P(placed=Yes)
    ("High",   "High",   "High"): 0.92,
    ("High",   "High",   "Low"):  0.80,
    ("High",   "Medium", "High"): 0.75,
    ("High",   "Medium", "Low"):  0.60,
    ("High",   "Low",    "High"): 0.55,
    ("High",   "Low",    "Low"):  0.40,
    ("Medium", "High",   "High"): 0.70,
    ("Medium", "High",   "Low"):  0.58,
    ("Medium", "Medium", "High"): 0.50,
    ("Medium", "Medium", "Low"):  0.38,
    ("Medium", "Low",    "High"): 0.30,
    ("Medium", "Low",    "Low"):  0.20,
    ("Low",    "High",   "High"): 0.35,
    ("Low",    "High",   "Low"):  0.25,
    ("Low",    "Medium", "High"): 0.22,
    ("Low",    "Medium", "Low"):  0.15,
    ("Low",    "Low",    "High"): 0.10,
    ("Low",    "Low",    "Low"):  0.05,
}


def _discretize(value, thresholds, labels):
    """Helper: convert numeric value to discrete category."""
    for i, t in enumerate(thresholds):
        if value <= t:
            return labels[i]
    return labels[-1]


def compute_placement_probability(student_features):
    """
    Bayesian-style placement prediction using a pre-defined CPT.

    A real Bayesian network would learn CPTs from data and propagate
    beliefs through the network. Here we use a lookup table that captures
    the conditional probability of placement given three factors.

    Args:
        student_features: dict with:
            'skills_count'   : int  (number of skills known)
            'gpa'            : float
            'projects_count' : int

    Returns: dict with 'probability', 'factors', 'explanation'.
    """
    skills_count   = student_features.get("skills_count", 0)
    gpa            = student_features.get("gpa", 0.0)
    projects_count = student_features.get("projects_count", 0)

    # Discretize continuous values into categorical levels
    skills_level   = _discretize(skills_count,   [4, 9],   ["Low", "Medium", "High"])
    gpa_level      = _discretize(gpa,            [6.5, 8.0], ["Low", "Medium", "High"])
    projects_level = _discretize(projects_count, [1],       ["Low", "High"])

    key = (skills_level, gpa_level, projects_level)
    prob = PLACEMENT_CPT.get(key, 0.1)

    # Factor contributions (marginal influence analysis)
    factor_scores = {
        "Skills Level":    {"Low": -0.3, "Medium": 0.0, "High": 0.3}.get(skills_level, 0),
        "GPA Level":       {"Low": -0.2, "Medium": 0.0, "High": 0.2}.get(gpa_level, 0),
        "Projects Count":  {"Low": -0.1, "High": 0.1}.get(projects_level, 0),
    }

    explanation_lines = [
        f"📊 Placement Probability: {prob * 100:.1f}%",
        "",
        "🔍 Factor Analysis:",
        f"  • Skills Level  : {skills_level}  (you know {skills_count} skills)",
        f"  • GPA Level     : {gpa_level}  (GPA = {gpa:.1f})",
        f"  • Projects Count: {projects_level}  ({projects_count} project(s))",
        "",
        "💡 Recommendations:",
    ]

    if skills_level == "Low":
        explanation_lines.append("  → Learn more skills to move from Low → Medium → High tier.")
    if gpa_level == "Low":
        explanation_lines.append("  → Improve GPA; it significantly boosts placement odds.")
    if projects_level == "Low":
        explanation_lines.append("  → Build at least 2 portfolio projects to stand out.")
    if prob >= 0.70:
        explanation_lines.append("  🌟 Strong placement profile! Keep up the momentum.")
    elif prob >= 0.40:
        explanation_lines.append("  📈 Moderate profile. Focus on weakest factor above.")
    else:
        explanation_lines.append("  ⚠️  Profile needs significant improvement. Stay consistent!")

    return {
        "probability": prob,
        "skills_level": skills_level,
        "gpa_level": gpa_level,
        "projects_level": projects_level,
        "factor_scores": factor_scores,
        "explanation": "\n".join(explanation_lines)
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4.7  HMM-STYLE LEARNING PROGRESS TRACKING
# ─────────────────────────────────────────────────────────────────────────────

# Hidden states of the student's learning mind
HMM_STATES = ["Focused", "Struggling", "Burnout"]

# State transition probabilities: P(next_state | current_state)
# A student who is Focused tends to stay Focused, but can Struggle.
# A Struggling student may recover (Focused) or burn out.
# A Burned-out student is hard to recover.
HMM_TRANSITION = {
    "Focused":    {"Focused": 0.70, "Struggling": 0.25, "Burnout": 0.05},
    "Struggling": {"Focused": 0.35, "Struggling": 0.45, "Burnout": 0.20},
    "Burnout":    {"Focused": 0.10, "Struggling": 0.30, "Burnout": 0.60},
}

# Emission probabilities: P(observation | hidden_state)
# Observations: (quiz_score, login_freq, session_duration)
# Each is "high" or "low".
HMM_EMISSION = {
    # State → quiz_high, login_high, session_long
    "Focused":    {"quiz_high": 0.80, "quiz_low": 0.20,
                   "login_high": 0.75, "login_low": 0.25,
                   "session_long": 0.70, "session_short": 0.30},
    "Struggling": {"quiz_high": 0.35, "quiz_low": 0.65,
                   "login_high": 0.50, "login_low": 0.50,
                   "session_long": 0.40, "session_short": 0.60},
    "Burnout":    {"quiz_high": 0.10, "quiz_low": 0.90,
                   "login_high": 0.15, "login_low": 0.85,
                   "session_long": 0.10, "session_short": 0.90},
}

HMM_INITIAL = {"Focused": 0.60, "Struggling": 0.30, "Burnout": 0.10}


def _emission_prob(state, observation):
    """
    Get the emission probability P(observation | state).
    observation is a dict: {'quiz': 'high'|'low',
                             'login': 'high'|'low',
                             'session': 'long'|'short'}
    We assume conditional independence of observations given state (naïve).
    """
    em = HMM_EMISSION[state]
    prob = 1.0
    prob *= em[f"quiz_{observation['quiz']}"]
    prob *= em[f"login_{observation['login']}"]
    prob *= em[f"session_{observation['session']}"]
    return prob


def infer_learning_state(observation_sequence):
    """
    Viterbi-style decoding: find the most probable sequence of hidden states
    given a sequence of observations.

    observation_sequence: list of dicts, each:
        {'quiz': 'high'|'low', 'login': 'high'|'low', 'session': 'long'|'short'}

    Returns: dict with 'state_sequence', 'current_state', 'explanation'.
    """
    if not observation_sequence:
        return {"state_sequence": [], "current_state": "Unknown",
                "explanation": "No observations provided."}

    T = len(observation_sequence)
    states = HMM_STATES

    # Viterbi DP tables
    viterbi = [{} for _ in range(T)]
    backtrack = [{} for _ in range(T)]

    # Initialization
    obs0 = observation_sequence[0]
    for s in states:
        viterbi[0][s] = HMM_INITIAL[s] * _emission_prob(s, obs0)
        backtrack[0][s] = None

    # Recursion
    for t in range(1, T):
        obs_t = observation_sequence[t]
        for s in states:
            best_prob = -1
            best_prev = None
            for prev_s in states:
                p = (viterbi[t-1][prev_s]
                     * HMM_TRANSITION[prev_s][s]
                     * _emission_prob(s, obs_t))
                if p > best_prob:
                    best_prob = p
                    best_prev = prev_s
            viterbi[t][s] = best_prob
            backtrack[t][s] = best_prev

    # Termination: best final state
    best_final = max(states, key=lambda s: viterbi[T-1][s])
    state_sequence = [best_final]

    # Backtrack to recover full sequence
    for t in range(T-1, 0, -1):
        state_sequence.insert(0, backtrack[t][state_sequence[0]])

    current_state = state_sequence[-1]
    state_messages = {
        "Focused":    "🟢 Student seems FOCUSED – great momentum! Keep challenging yourself.",
        "Struggling": "🟡 Student seems STRUGGLING – consider seeking help or lighter topics.",
        "Burnout":    "🔴 Student seems BURNED OUT – take a break and rest before continuing.",
    }

    explanation_lines = ["🧠 HMM Learning State Analysis:"]
    for t, (obs, state) in enumerate(zip(observation_sequence, state_sequence)):
        explanation_lines.append(
            f"  Week {t+1}: Quiz={obs['quiz']}, Login={obs['login']}, "
            f"Session={obs['session']} → State: {state}"
        )
    explanation_lines.append(f"\n{state_messages.get(current_state, '')}")

    return {
        "state_sequence": state_sequence,
        "current_state": current_state,
        "explanation": "\n".join(explanation_lines),
    }


def generate_dummy_observations(n_weeks=4, seed=42):
    """Generate synthetic weekly observation data for demo purposes."""
    random.seed(seed)
    quizzes  = ["high", "low"]
    logins   = ["high", "low"]
    sessions = ["long", "short"]
    return [
        {
            "quiz":    random.choice(quizzes),
            "login":   random.choice(logins),
            "session": random.choice(sessions)
        }
        for _ in range(n_weeks)
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 4.8  NLP + EXPERT SYSTEM – CAREER MENTOR BOT
# ─────────────────────────────────────────────────────────────────────────────

# Intent patterns: regex → intent label
INTENT_PATTERNS = [
    (r"\b(want|become|be|goal|aim|aspire)\b.*(data analyst|analyst)",     "set_goal_data_analyst"),
    (r"\b(want|become|be|goal|aim)\b.*(ml engineer|machine learning)",    "set_goal_ml_engineer"),
    (r"\b(want|become|be|goal|aim)\b.*(full.?stack|web developer)",       "set_goal_fullstack"),
    (r"\b(want|become|be|goal|aim)\b.*(cyber|security|hacker)",           "set_goal_cybersec"),
    (r"\b(path|roadmap|how|learn|steps)\b.*(data analyst)",               "ask_path_data_analyst"),
    (r"\b(path|roadmap|how|learn|steps)\b.*(ml|machine learning)",        "ask_path_ml"),
    (r"\b(path|roadmap|how|learn|steps)\b.*(full.?stack|web)",            "ask_path_fullstack"),
    (r"\b(path|roadmap|how|learn|steps)\b.*(cyber|security)",             "ask_path_cybersec"),
    (r"\b(eligible|qualify|internship|google)\b",                         "check_google_eligibility"),
    (r"\b(eligible|qualify|amazon|sde)\b",                                "check_amazon_eligibility"),
    (r"\b(progress|status|state|how am i|doing)\b",                       "status_progress"),
    (r"\b(placement|chance|probability|job|hired)\b",                     "check_placement"),
    (r"\b(hello|hi|hey|start|help)\b",                                    "greeting"),
]

# Entity extraction: canonical role names
ROLE_ENTITIES = {
    "data analyst":    "Data Analyst Role",
    "ml engineer":     "ML Engineer Role",
    "machine learning": "ML Engineer Role",
    "full stack":      "Full Stack Dev Role",
    "fullstack":       "Full Stack Dev Role",
    "web developer":   "Full Stack Dev Role",
    "cyber security":  "Cyber Security Analyst",
    "cybersecurity":   "Cyber Security Analyst",
    "security":        "Cyber Security Analyst",
}

ROLE_START_SKILLS = {
    "Data Analyst Role":      "Python Basics",
    "ML Engineer Role":       "Python Basics",
    "Full Stack Dev Role":    "HTML",
    "Cyber Security Analyst": "Networking Basics",
}


def parse_user_query(text):
    """
    Basic NLP: classify intent and extract named entities from text.

    Steps:
      1. Lowercase + simple token normalization.
      2. Match against regex intent patterns.
      3. Extract role/company entities with keyword matching.

    Returns: dict with 'intent', 'role_entity', 'raw_text'.
    """
    text_lower = text.lower().strip()
    intent = "unknown"

    for pattern, intent_label in INTENT_PATTERNS:
        if re.search(pattern, text_lower):
            intent = intent_label
            break

    # Entity extraction
    role_entity = None
    for keyword, role_name in ROLE_ENTITIES.items():
        if keyword in text_lower:
            role_entity = role_name
            break

    # Timeline extraction
    timeline = None
    timeline_match = re.search(r"(next|in)\s+(\d+)\s+(year|month|week)", text_lower)
    if timeline_match:
        timeline = f"{timeline_match.group(2)} {timeline_match.group(3)}(s)"

    return {"intent": intent, "role_entity": role_entity, "timeline": timeline, "raw_text": text}


def career_mentor_response(text, student_profile, graph, rules=None):
    """
    Career Mentor Bot: parse the query, dispatch to backend modules,
    and return a friendly natural-language response string.
    """
    parsed = parse_user_query(text)
    intent = parsed["intent"]
    role_entity = parsed["role_entity"]
    timeline = parsed["timeline"]
    lines = []

    # ── Greeting ──────────────────────────────────────────────────────────
    if intent == "greeting":
        lines.append("👋 Hello! I'm PathFinder AI – your career mentor.")
        lines.append("You can ask me things like:")
        lines.append("  • 'I want to become a Data Analyst'")
        lines.append("  • 'Am I eligible for a Google internship?'")
        lines.append("  • 'What's my placement probability?'")
        return "\n".join(lines)

    # ── Ask for a path ─────────────────────────────────────────────────────
    if intent.startswith("ask_path") or intent.startswith("set_goal"):
        if role_entity is None:
            # try inferring from intent
            role_map = {
                "ask_path_data_analyst": "Data Analyst Role",
                "ask_path_ml":           "ML Engineer Role",
                "ask_path_fullstack":    "Full Stack Dev Role",
                "ask_path_cybersec":     "Cyber Security Analyst",
                "set_goal_data_analyst": "Data Analyst Role",
                "set_goal_ml_engineer":  "ML Engineer Role",
                "set_goal_fullstack":    "Full Stack Dev Role",
                "set_goal_cybersec":     "Cyber Security Analyst",
            }
            role_entity = role_map.get(intent)

        if role_entity:
            student_skills = set(student_profile.get("skills", []))
            start = ROLE_START_SKILLS.get(role_entity, "Zero Knowledge")

            # If student already knows some skills, try to find a better start
            for skill in ["OOP in Python", "Python Basics", "Intro to Programming"]:
                if skill in student_skills:
                    start = skill
                    break

            path, effort = a_star_career_path(graph, start, role_entity)

            if path:
                lines.append(f"🗺️  Optimal path to **{role_entity}** (starting from '{start}'):")
                for i, step in enumerate(path):
                    prefix = "📌" if i == 0 else ("🏆" if i == len(path)-1 else f"  {i}.")
                    lines.append(f"  {prefix} {step}")
                lines.append(f"\n⏱️  Total estimated effort: **{effort} units** (time + difficulty combined)")
                if timeline:
                    lines.append(f"🗓️  Timeline goal: {timeline} – a realistic plan is above!")
            else:
                lines.append(f"⚠️  Could not find a path to '{role_entity}' from '{start}'.")
        else:
            lines.append("🤔 I couldn't identify the target role. Try mentioning 'Data Analyst', 'ML Engineer', 'Full Stack Developer', or 'Cyber Security'.")
        return "\n".join(lines)

    # ── Eligibility checks ─────────────────────────────────────────────────
    if intent == "check_google_eligibility":
        result = backward_chaining_check_eligibility("Google Internship", student_profile)
        lines.append(result["explanation"])
        return "\n".join(lines)

    if intent == "check_amazon_eligibility":
        result = backward_chaining_check_eligibility("Amazon SDE Internship", student_profile)
        lines.append(result["explanation"])
        return "\n".join(lines)

    # ── Placement probability ──────────────────────────────────────────────
    if intent == "check_placement":
        features = {
            "skills_count":   len(student_profile.get("skills", [])),
            "gpa":            student_profile.get("gpa", 0.0),
            "projects_count": student_profile.get("projects", 0),
        }
        result = compute_placement_probability(features)
        lines.append(result["explanation"])
        return "\n".join(lines)

    # ── Progress / HMM state ───────────────────────────────────────────────
    if intent == "status_progress":
        obs_seq = generate_dummy_observations(n_weeks=4)
        result = infer_learning_state(obs_seq)
        lines.append(result["explanation"])
        features = {
            "skills_count":   len(student_profile.get("skills", [])),
            "gpa":            student_profile.get("gpa", 0.0),
            "projects_count": student_profile.get("projects", 0),
        }
        placement = compute_placement_probability(features)
        lines.append(f"\n{placement['explanation']}")
        return "\n".join(lines)

    # ── Unknown intent ─────────────────────────────────────────────────────
    lines.append("🤖 I didn't quite understand that. Try asking:")
    lines.append("  • 'I want to be a Data Analyst'")
    lines.append("  • 'How do I become a Full Stack Developer?'")
    lines.append("  • 'Am I eligible for Google internship?'")
    lines.append("  • 'What is my placement probability?'")
    lines.append("  • 'What is my current learning status?'")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# DEMO STUDENT PROFILES
# ─────────────────────────────────────────────────────────────────────────────

DEMO_PROFILES = {
    "Beginner": {
        "name": "Beginner",
        "skills": ["Zero Knowledge", "Intro to Programming"],
        "gpa": 6.0,
        "projects": 0,
        "badges": [],
    },
    "Intermediate": {
        "name": "Intermediate",
        "skills": [
            "Zero Knowledge", "Intro to Programming", "Python Basics",
            "OOP in Python", "SQL Basics", "Pandas", "Git & Version Control"
        ],
        "gpa": 7.8,
        "projects": 2,
        "badges": ["Kaggle Participation"],
    },
    "Advanced": {
        "name": "Advanced",
        "skills": [
            "Zero Knowledge", "Intro to Programming", "Python Basics",
            "OOP in Python", "Data Structures & Algo", "Statistics & Prob",
            "Machine Learning", "Deep Learning", "SQL Basics", "Pandas",
            "Data Visualization", "Linear Algebra", "Git & Version Control"
        ],
        "gpa": 9.1,
        "projects": 5,
        "badges": ["Competitive Programming Badge", "Kaggle Participation"],
    },
    "Web Dev Track": {
        "name": "Web Dev Track",
        "skills": [
            "Zero Knowledge", "HTML", "CSS", "JavaScript",
            "React", "Python Basics", "SQL Basics", "Databases (SQL+NoSQL)"
        ],
        "gpa": 7.2,
        "projects": 3,
        "badges": [],
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# GENERATE OUTPUT FILES (skill_graph.png + skill_tree.csv)
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_outputs():
    """Generate skill graph image and CSV export."""
    G = load_skill_graph()
    img_path = visualize_skill_graph(G)
    csv_path = export_skill_tree_csv(G)
    print(f"✅ Skill graph saved → {img_path}")
    print(f"✅ Skill tree CSV  → {csv_path}")
    return G, img_path, csv_path


if __name__ == "__main__":
    print("PathFinder AI Core Module – generating output files…")
    generate_all_outputs()
    print("Done.")
