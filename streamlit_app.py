"""
PathFinder AI — Streamlit UI
Run with: streamlit run streamlit_app.py

This file mirrors all features from the Flask/HTML version but uses Streamlit.
Use this if streamlit is installed in your environment.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

try:
    import streamlit as st
except ImportError:
    print("Streamlit not installed. Run the Flask version instead: python app.py")
    sys.exit(1)

from pathfinder_core import (
    load_skill_graph, visualize_skill_graph, export_skill_tree_csv,
    bfs_shortest_prereq_path, dfs_explore_specialization, a_star_career_path,
    forward_chaining_unlock_tracks, backward_chaining_check_eligibility,
    partial_order_plan, compute_placement_probability,
    infer_learning_state, generate_dummy_observations,
    career_mentor_response, DEMO_PROFILES, BACKWARD_CHAINING_GOALS,
    generate_all_outputs
)

st.set_page_config(page_title="PathFinder AI", page_icon="🧭", layout="wide")

st.markdown("""
<style>
    .main { background: #070c14; }
    .stApp { background: #070c14; color: #e4edf8; }
    .stButton>button { background: #3d8ef0; color: white; border: none; border-radius: 8px; }
    .stButton>button:hover { background: #5fa0f5; }
</style>""", unsafe_allow_html=True)

# ── Load graph once ────────────────────────────────────────────────────────────
@st.cache_resource
def get_graph():
    return load_skill_graph()

G = get_graph()
os.makedirs("output", exist_ok=True)

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧭 PathFinder AI")
    st.caption("Career Trajectory & Skill-Mapping System")
    st.divider()

    profile_choice = st.selectbox("Demo Profile", list(DEMO_PROFILES.keys()) + ["Custom"])

    if profile_choice == "Custom":
        gpa      = st.number_input("GPA (0–10)", 0.0, 10.0, 7.0, 0.1)
        projects = st.number_input("Projects Count", 0, 20, 1)
        all_skills_list = [n for n, d in G.nodes(data=True) if d.get("category") != "role"]
        skills = st.multiselect("Known Skills", all_skills_list, default=all_skills_list[:3])
        badges = st.multiselect("Badges", ["Competitive Programming Badge", "Kaggle Participation"])
        student = {"name": "Custom", "skills": skills, "gpa": gpa, "projects": projects, "badges": badges}
    else:
        student = DEMO_PROFILES[profile_choice]
        st.info(f"**GPA:** {student['gpa']}  |  **Skills:** {len(student['skills'])}  |  **Projects:** {student['projects']}")

# ── Tabs ────────────────────────────────────────────────────────────────────────
tabs = st.tabs(["🌐 Skill Graph", "🗺️ Career Path (A*)", "🔍 BFS / DFS",
                "⛓️ Chaining", "📋 Planner", "📊 Placement & HMM", "🤖 Mentor Bot"])

# ────────── TAB 1: Skill Graph ──────────────────────────────────────────────────
with tabs[0]:
    st.header("Skill Graph DAG")
    st.caption("Directed Acyclic Graph of all skills and career roles.")

    if st.button("🖼️ Render / Refresh Graph"):
        img_path = visualize_skill_graph(G, "output/skill_graph.png")
        st.success(f"Saved → {img_path}")

    if os.path.exists("output/skill_graph.png"):
        st.image("output/skill_graph.png", use_column_width=True)
    else:
        st.info("Click 'Render Graph' to generate the visualization.")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Nodes", G.number_of_nodes())
        st.metric("Total Edges", G.number_of_edges())
    with col2:
        role_count = sum(1 for _, d in G.nodes(data=True) if d.get("category") == "role")
        st.metric("Role Milestones", role_count)
        st.metric("Skill Nodes", G.number_of_nodes() - role_count)

    st.divider()
    if st.button("Export Skill Tree CSV"):
        csv_path = export_skill_tree_csv(G)
        st.success(f"Exported → {csv_path}")

# ────────── TAB 2: A* ──────────────────────────────────────────────────────────
with tabs[1]:
    st.header("Career Path Planner (A*)")
    st.caption("A* search minimises total effort (time_cost + difficulty) along the path.")

    skill_nodes = sorted([n for n, d in G.nodes(data=True) if d.get("category") != "role"])
    role_nodes  = sorted([n for n, d in G.nodes(data=True) if d.get("category") == "role"])

    col1, col2 = st.columns(2)
    with col1:
        start_skill = st.selectbox("Start Skill", skill_nodes, index=0)
    with col2:
        goal_role   = st.selectbox("Target Role", role_nodes, index=0)

    if st.button("⚡ Find Optimal Path (A*)"):
        path, effort = a_star_career_path(G, start_skill, goal_role)
        if path:
            st.success(f"Path found! Total effort: **{effort}** units")
            st.markdown(" → ".join([f"`{p}`" for p in path]))
        else:
            st.error("No path found between these nodes.")

# ────────── TAB 3: BFS / DFS ───────────────────────────────────────────────────
with tabs[2]:
    st.header("BFS / DFS Search")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("BFS – Shortest Path")
        bfs_start = st.selectbox("BFS Start", skill_nodes, key="bs")
        bfs_end   = st.selectbox("BFS End",   skill_nodes, index=2, key="be")
        if st.button("Run BFS"):
            path = bfs_shortest_prereq_path(G, bfs_start, bfs_end)
            if path:
                st.success(f"Shortest path ({len(path)-1} steps):")
                st.markdown(" → ".join([f"`{p}`" for p in path]))
            else:
                st.error("No path found.")

    with col2:
        st.subheader("DFS – Specialisation Tree")
        dfs_root = st.selectbox("DFS Root", skill_nodes, key="dr")
        if st.button("Run DFS"):
            visited = dfs_explore_specialization(G, dfs_root)
            st.info(f"{len(visited)} reachable nodes (DFS order):")
            st.write(visited)

# ────────── TAB 4: Chaining ────────────────────────────────────────────────────
with tabs[3]:
    st.header("Inference Engine — Chaining")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Forward Chaining")
        if st.button("▶ Run Forward Chaining"):
            result = forward_chaining_unlock_tracks(student["skills"])
            for msg in result["messages"]:
                if "✅" in msg:
                    st.success(msg)
                else:
                    st.info(msg)

    with col2:
        st.subheader("Backward Chaining")
        goal = st.selectbox("Goal", list(BACKWARD_CHAINING_GOALS.keys()))
        if st.button("◀ Check Eligibility"):
            result = backward_chaining_check_eligibility(goal, student)
            if result["eligible"]:
                st.balloons()
                st.success(result["explanation"])
            else:
                st.error(result["explanation"])

# ────────── TAB 5: Partial-Order Planner ───────────────────────────────────────
with tabs[4]:
    st.header("Partial-Order Planner")
    st.caption("Topological sort produces a valid schedule respecting all task constraints.")

    if st.button("📋 Generate Plan"):
        tasks = [
            "Learn HTML","Learn CSS","Learn JavaScript","Build Personal Website",
            "Write Resume","Create GitHub Profile","Apply for Jobs"
        ]
        prereqs = {
            "Learn CSS": ["Learn HTML"],
            "Learn JavaScript": ["Learn CSS"],
            "Build Personal Website": ["Learn HTML","Learn CSS"],
            "Apply for Jobs": ["Write Resume","Create GitHub Profile","Build Personal Website"],
        }
        result = partial_order_plan(tasks, prereqs)
        st.text(result["explanation"])

# ────────── TAB 6: Placement & HMM ────────────────────────────────────────────
with tabs[5]:
    st.header("Placement Prediction & Learning State")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 Bayesian Placement Prediction")
        if st.button("Compute P(Placement=Yes)"):
            features = {
                "skills_count":   len(student["skills"]),
                "gpa":            student["gpa"],
                "projects_count": student["projects"],
            }
            result = compute_placement_probability(features)
            st.metric("Placement Probability", f"{result['probability']*100:.1f}%")
            st.progress(result["probability"])
            st.text(result["explanation"])

    with col2:
        st.subheader("🧠 HMM Learning State")
        n_weeks = st.slider("Observation Weeks", 2, 8, 4)
        if st.button("Infer Learning State (Viterbi)"):
            obs_seq = generate_dummy_observations(n_weeks=n_weeks)
            result  = infer_learning_state(obs_seq)
            state_colors = {"Focused":"🟢","Struggling":"🟡","Burnout":"🔴"}
            st.metric("Current State",
                      f"{state_colors.get(result['current_state'],'')} {result['current_state']}")
            st.text(result["explanation"])

# ────────── TAB 7: Mentor Bot ──────────────────────────────────────────────────
with tabs[6]:
    st.header("🤖 Career Mentor Bot")
    st.caption("NLP-powered expert system — type a natural language query below.")

    user_input = st.text_input("Your question:", placeholder="e.g., I want to become a Data Analyst by next year")
    if st.button("Ask PathFinder AI →") and user_input:
        response = career_mentor_response(user_input, student, G)
        st.info(response)

    st.divider()
    st.caption("💡 Try asking:")
    examples = [
        "I want to become a Data Analyst",
        "How do I become an ML Engineer?",
        "Am I eligible for a Google internship?",
        "What is my placement probability?",
        "What is my current learning status?",
    ]
    for ex in examples:
        st.code(ex, language="text")
