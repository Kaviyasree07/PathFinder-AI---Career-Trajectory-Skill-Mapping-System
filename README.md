# PathFinder AI 🧭
### Autonomous Career Trajectory & Skill-Mapping System
> Final Year / Mini-Project | Artificial Intelligence

---

## 🚀 Quick Start

### Option 1 — Flask (works everywhere Python + Flask is available)
```bash
pip install flask networkx matplotlib pandas
python app.py
# Open http://localhost:5000
```

### Option 2 — Streamlit (if streamlit is installed)
```bash
pip install streamlit networkx matplotlib pandas
streamlit run streamlit_app.py
```

### Generate outputs only (no server)
```bash
python pathfinder_core.py
# Creates output/skill_graph.png and output/skill_tree.csv
```

---

## 📦 Dependencies

| Library     | Purpose                      | Required? |
|-------------|------------------------------|-----------|
| `networkx`  | DAG skill tree                | ✅ Yes    |
| `matplotlib`| Graph visualization           | ✅ Yes    |
| `pandas`    | Data handling (CSV export)    | ✅ Yes    |
| `flask`     | Web UI server                 | ✅ Yes (for Flask UI) |
| `streamlit` | Alternative UI                | Optional  |
| `pgmpy`     | Bayesian networks (advanced)  | Optional (uses CPT table fallback) |
| `hmmlearn`  | HMM library (advanced)        | Optional (uses custom Viterbi fallback) |
| `nltk`/`spacy` | NLP (advanced)             | Optional (uses regex fallback) |

All core AI logic works with **only** networkx + matplotlib (graceful degradation).

---

## 🏗️ Architecture

```
pathfinder/
├── pathfinder_core.py   ← ALL AI MODULES (BFS, DFS, A*, Chaining, Bayesian, HMM, NLP)
├── app.py               ← Flask REST API + serves index.html
├── streamlit_app.py     ← Streamlit alternative UI
├── index.html           ← Single-file web frontend
└── output/
    ├── skill_graph.png  ← DAG visualization (auto-generated)
    └── skill_tree.csv   ← Edge list CSV (auto-generated)
```

---

## 🧠 AI Modules Implemented

### 4.1 Skill Tree (DAG)
- **Library**: NetworkX DiGraph
- **Nodes**: 28 (24 skills + 4 roles)
- **Edges**: 34 prerequisite relationships
- **Attributes**: `time_cost` (weeks), `difficulty` (1–5)
- **Careers**: Data Analyst, ML Engineer, Full Stack Dev, Cyber Security Analyst

### 4.2 Search Algorithms
| Algorithm | Function | Use Case |
|-----------|----------|----------|
| **BFS** | `bfs_shortest_prereq_path()` | Minimum steps between skills |
| **DFS** | `dfs_explore_specialization()` | All reachable skills from a root |
| **A\*** | `a_star_career_path()` | Optimal path minimising time+difficulty |

### 4.3 Forward Chaining
- 6 production rules (IF conditions → THEN unlock track)
- Iterative firing until stable (fixed-point semantics)
- `forward_chaining_unlock_tracks(student_skills, rules)`

### 4.4 Backward Chaining
- Goals: Google Internship, Amazon SDE, Data Science Job, Full Stack Job
- Checks: GPA threshold, required skills, badges
- `backward_chaining_check_eligibility(goal, student_profile)`

### 4.5 Partial-Order Planning
- Kahn's algorithm (BFS topological sort)
- Identifies parallel task groups
- `partial_order_plan(tasks, prerequisites)`

### 4.6 Bayesian Placement Prediction
- Discrete CPT: P(Placement | Skills_Level, GPA_Level, Projects)
- 18-entry lookup table with realistic probabilities
- `compute_placement_probability(student_features)`

### 4.7 HMM Learning Progress
- Hidden states: Focused, Struggling, Burnout
- Observations: Quiz score, Login frequency, Session duration
- Viterbi decoding for most probable state sequence
- `infer_learning_state(observation_sequence)`

### 4.8 NLP Career Mentor Bot
- Regex-based intent classification (13 intents)
- Keyword entity extraction (roles, companies, timelines)
- Dispatches to appropriate backend AI module
- `career_mentor_response(text, student_profile, graph)`

---

## 🎓 Key AI Concepts Demonstrated

| Concept | Where in Code |
|---------|--------------|
| Graph representation | `load_skill_graph()` — networkx DiGraph |
| State space search | `bfs_shortest_prereq_path()`, `a_star_career_path()` |
| Heuristic functions | `heuristic()` inside `a_star_career_path()` |
| Forward chaining | `forward_chaining_unlock_tracks()` — data-driven inference |
| Backward chaining | `backward_chaining_check_eligibility()` — goal-driven inference |
| Constraint satisfaction | `partial_order_plan()` — topological ordering |
| Probabilistic reasoning | `PLACEMENT_CPT` — conditional probability tables |
| Hidden Markov Model | `infer_learning_state()` — Viterbi algorithm |
| NLP intent parsing | `parse_user_query()` — regex + keyword extraction |

---

## 📊 Demo Profiles

| Profile | Skills | GPA | Projects | Use Case |
|---------|--------|-----|----------|----------|
| Beginner | 2 | 6.0 | 0 | First-year student |
| Intermediate | 7 | 7.8 | 2 | Mid-program student |
| Advanced | 13 | 9.1 | 5 | Final-year / intern-ready |
| Web Dev Track | 8 | 7.2 | 3 | Frontend/Full Stack focus |

---

## 💡 Sample Queries for Mentor Bot

```
"I want to become a Data Analyst"
"How do I become an ML Engineer by next year?"
"Am I eligible for a Google internship?"
"Check my Amazon SDE eligibility"
"What is my placement probability?"
"What is my current learning status?"
"I want to be a Full Stack Developer"
"Show me the path to Cyber Security"
```
