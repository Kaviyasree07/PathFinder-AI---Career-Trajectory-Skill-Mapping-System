"""
PathFinder AI – Flask Web Application
Serves the complete interactive UI for the PathFinder AI system.
Run with:  python app.py
Then open: http://localhost:5000
"""
 
import os
import sys
import json
import base64
import io
sys.path.insert(0, os.path.dirname(__file__))
 
from flask import Flask, request, jsonify, send_from_directory
from pathfinder_core import (
    load_skill_graph, visualize_skill_graph, export_skill_tree_csv,
    bfs_shortest_prereq_path, dfs_explore_specialization, a_star_career_path,
    forward_chaining_unlock_tracks, backward_chaining_check_eligibility,
    partial_order_plan, compute_placement_probability,
    infer_learning_state, generate_dummy_observations,
    career_mentor_response, parse_user_query,
    DEMO_PROFILES, BACKWARD_CHAINING_GOALS
)
 
# Use the folder where app.py lives as the base — works no matter where you run from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
 
app = Flask(__name__, static_folder=BASE_DIR)
G = load_skill_graph()  # Load graph once at startup
 
# ── Generate output files on startup ──────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)
visualize_skill_graph(G, os.path.join(OUTPUT_DIR, "skill_graph.png"))
export_skill_tree_csv(G, os.path.join(OUTPUT_DIR, "skill_tree.csv"))
 
 
def graph_to_json():
    """Convert networkx graph to JSON-serialisable dict for the frontend."""
    nodes = []
    for node, attrs in G.nodes(data=True):
        nodes.append({"id": node, **attrs})
 
    edges = []
    for u, v, d in G.edges(data=True):
        edges.append({"source": u, "target": v, **d})
 
    return {"nodes": nodes, "edges": edges}
 
 
def get_student_profile(data):
    """
    Build student profile from request data.
    The frontend sends the full currentProfile object directly (skills, gpa,
    projects, badges) so we read those fields first.
    Only fall back to a named demo profile when NO skill data is present.
    """
    # Frontend sends profile fields directly — use them if present
    if "gpa" in data or "skills" in data:
        return {
            "name":     data.get("name", "Custom"),
            "skills":   data.get("skills", []),
            "gpa":      float(data.get("gpa", 6.0)),
            "projects": int(data.get("projects", 0)),
            "badges":   data.get("badges", []),
        }
    # Fallback: look up a named demo profile
    profile_name = data.get("profile", "Beginner")
    return DEMO_PROFILES.get(profile_name, DEMO_PROFILES["Beginner"])
 
 
# ─────────────────────────────────────────────────────────────────────────────
# API ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────
 
@app.route("/api/graph")
def api_graph():
    return jsonify(graph_to_json())
 
 
@app.route("/api/graph_image")
def api_graph_image():
    """Return the skill graph PNG as base64."""
    with open(os.path.join(OUTPUT_DIR, "skill_graph.png"), "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()
    return jsonify({"image": img_b64})
 
 
@app.route("/api/profiles")
def api_profiles():
    result = {}
    for name, p in DEMO_PROFILES.items():
        result[name] = {
            "skills": p["skills"],
            "gpa": p["gpa"],
            "projects": p["projects"],
            "badges": p["badges"],
        }
    return jsonify(result)
 
 
@app.route("/api/all_skills")
def api_all_skills():
    skills = sorted([n for n, d in G.nodes(data=True) if d.get("category") != "role"])
    roles  = sorted([n for n, d in G.nodes(data=True) if d.get("category") == "role"])
    return jsonify({"skills": skills, "roles": roles})
 
 
@app.route("/api/bfs", methods=["POST"])
def api_bfs():
    data  = request.json
    start = data.get("start", "Zero Knowledge")
    end   = data.get("end",   "Python Basics")
    path  = bfs_shortest_prereq_path(G, start, end)
    return jsonify({"path": path, "steps": len(path) - 1 if path else 0})
 
 
@app.route("/api/dfs", methods=["POST"])
def api_dfs():
    data  = request.json
    root  = data.get("root", "Zero Knowledge")
    nodes = dfs_explore_specialization(G, root)
    return jsonify({"visited": nodes, "count": len(nodes)})
 
 
@app.route("/api/astar", methods=["POST"])
def api_astar():
    data  = request.json
    start = data.get("start", "Zero Knowledge")
    goal  = data.get("goal",  "Data Analyst Role")
    path, effort = a_star_career_path(G, start, goal)
    return jsonify({"path": path, "total_effort": effort})
 
 
@app.route("/api/forward_chain", methods=["POST"])
def api_forward_chain():
    data    = request.json
    profile = get_student_profile(data)
    result  = forward_chaining_unlock_tracks(profile["skills"])
    return jsonify(result)
 
 
@app.route("/api/backward_chain", methods=["POST"])
def api_backward_chain():
    data    = request.json
    goal    = data.get("goal", "Google Internship")
    profile = get_student_profile(data)
    result  = backward_chaining_check_eligibility(goal, profile)
    return jsonify(result)
 
 
@app.route("/api/partial_order")
def api_partial_order():
    tasks = [
        "Learn HTML", "Learn CSS", "Learn JavaScript",
        "Build Personal Website", "Write Resume",
        "Create GitHub Profile", "Apply for Jobs"
    ]
    prerequisites = {
        "Learn CSS":            ["Learn HTML"],
        "Learn JavaScript":     ["Learn CSS"],
        "Build Personal Website": ["Learn HTML", "Learn CSS"],
        "Apply for Jobs":       ["Write Resume", "Create GitHub Profile", "Build Personal Website"],
    }
    result = partial_order_plan(tasks, prerequisites)
    # Convert sets to lists so Flask jsonify can serialize them
    result["parallel_groups"] = [list(g) for g in result["parallel_groups"]]
    return jsonify(result)
 
 
@app.route("/api/placement", methods=["POST"])
def api_placement():
    data    = request.json
    profile = get_student_profile(data)
    features = {
        "skills_count":   len(profile["skills"]),
        "gpa":            profile["gpa"],
        "projects_count": profile["projects"],
    }
    result = compute_placement_probability(features)
    # Make serialisable
    result["probability_pct"] = round(result["probability"] * 100, 1)
    return jsonify(result)
 
 
@app.route("/api/hmm", methods=["POST"])
def api_hmm():
    data = request.json
    obs_raw = data.get("observations")
    if obs_raw:
        obs_seq = obs_raw
    else:
        # Generate synthetic observations
        n_weeks = int(data.get("weeks", 4))
        obs_seq = generate_dummy_observations(n_weeks=n_weeks)
    result = infer_learning_state(obs_seq)
    result["observations"] = obs_seq
    return jsonify(result)
 
 
@app.route("/api/mentor", methods=["POST"])
def api_mentor():
    data    = request.json
    text    = data.get("text", "")
    profile = get_student_profile(data)
    parsed  = parse_user_query(text)
    response = career_mentor_response(text, profile, G)
    return jsonify({"intent": parsed["intent"],
                    "role_entity": parsed["role_entity"],
                    "response": response})
 
 
@app.route("/api/goals")
def api_goals():
    return jsonify({"goals": list(BACKWARD_CHAINING_GOALS.keys())})
 
 
# ─────────────────────────────────────────────────────────────────────────────
# SERVE FRONTEND
# ─────────────────────────────────────────────────────────────────────────────
 
@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")
 
 
@app.route("/output/<path:filename>")
def serve_output(filename):
    return send_from_directory(OUTPUT_DIR, filename)
 
 
if __name__ == "__main__":
    print("🚀 PathFinder AI starting on http://localhost:5000")
    app.run(debug=True, port=5000)
 