import json
import numpy as np
import pandas as pd
from typing import List
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from pydantic import BaseModel

# ================================
# 1. KNOWLEDGE BASE
# ================================
tox_dataset = {
    "Ethanol":         {"safe": 0.08, "toxic": 0.3,   "lethal": 0.5,   "unit": "g/dL",  "desc": "Blood alcohol content."},
    "Paracetamol":     {"safe": 20,   "toxic": 150,  "lethal": 300,  "unit": "mg/L",  "desc": "Hepatotoxic at high doses."},
    "Morphine":        {"safe": 0.1,  "toxic": 0.5,   "lethal": 2.0,   "unit": "mg/L",  "desc": "Opioid analgesic."},
    "Diazepam":        {"safe": 0.5,  "toxic": 2.0,   "lethal": 5.0,   "unit": "mg/L",  "desc": "Benzodiazepine sedative."},
    "Cocaine":         {"safe": 0.5,  "toxic": 3.0,   "lethal": 10.0,  "unit": "mg/L",  "desc": "CNS stimulant."},
    "Fentanyl":        {"safe": 0.002,"toxic": 0.01,  "lethal": 0.03,  "unit": "mg/L",  "desc": "Potent synthetic opioid."},
    "Methamphetamine": {"safe": 0.5,  "toxic": 2.0,   "lethal": 5.0,   "unit": "mg/L",  "desc": "CNS stimulant."},
    "Caffeine":        {"safe": 10,   "toxic": 80,    "lethal": 200,   "unit": "mg/L",  "desc": "Common stimulant."},
    "Aspirin":         {"safe": 150,  "toxic": 450,   "lethal": 800,   "unit": "mg/L",  "desc": "NSAID analgesic."},
    "Lithium":         {"safe": 1.2,  "toxic": 2.0,   "lethal": 4.0,   "unit": "mEq/L", "desc": "Mood stabilizer."},
}

INTERACTION_RULES = [
    {"substances": ["Ethanol", "Diazepam"],        "severity": "CRITICAL", "message": "Ethanol + Diazepam: CNS depression synergy — combined lethal threshold significantly reduced.", "risk_multiplier": 1.5},
    {"substances": ["Ethanol", "Morphine"],         "severity": "CRITICAL", "message": "Ethanol + Morphine: Respiratory depression risk multiplied.", "risk_multiplier": 1.6},
    {"substances": ["Ethanol", "Fentanyl"],         "severity": "CRITICAL", "message": "Ethanol + Fentanyl: Extremely dangerous. Fentanyl toxicity greatly enhanced.", "risk_multiplier": 2.0},
    {"substances": ["Morphine", "Diazepam"],        "severity": "HIGH",     "message": "Morphine + Diazepam: Combined sedation significantly increases overdose risk.", "risk_multiplier": 1.4},
    {"substances": ["Cocaine", "Ethanol"],          "severity": "HIGH",     "message": "Cocaine + Ethanol: Produces cocaethylene — prolongs cardiac stress.", "risk_multiplier": 1.3},
    {"substances": ["Fentanyl", "Diazepam"],        "severity": "CRITICAL", "message": "Fentanyl + Diazepam: FDA black-box combination.", "risk_multiplier": 1.8},
    {"substances": ["Methamphetamine", "Cocaine"],  "severity": "HIGH",     "message": "Methamphetamine + Cocaine: Double stimulant load.", "risk_multiplier": 1.4},
]

# ================================
# 2. ML MODEL TRAINING
# ================================
rows = []
for name, info in tox_dataset.items():
    s, t, l = info["safe"], info["toxic"], info["lethal"]
    for _ in range(100):
        val = np.random.uniform(0, l * 1.5)
        label = 0 if val <= s else 1 if val <= t else 2 if val <= l else 3
        rows.append([val, s, t, l, label])

ml_df = pd.DataFrame(rows, columns=["value", "safe", "toxic", "lethal", "label"])
X = ml_df[["value", "safe", "toxic", "lethal"]]
y = ml_df["label"]
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)
label_map = {0: "SAFE", 1: "MODERATE", 2: "HIGH", 3: "CRITICAL"}

# ================================
# 3. LOGIC ENGINE
# ================================
class SubstanceInput(BaseModel):
    name: str
    value: float

class ToxRulesEngine:
    
    def __init__(self, kb):
        self.kb = kb

    def _explain(self, name, value, info, status):
        u = info.get("unit", "")
        if "SAFE" in status: return f"{name} is safe at {value:.3f} {u}."
        if "MODERATE" in status or "ELEVATED" in status: return f"{name} at {value:.3f} {u} exceeds safe limits."
        if "HIGH" in status or "TOXIC" in status: return f"TOXIC: {name} at {value:.3f} {u} needs immediate care."
        return f"EMERGENCY: {name} at {value:.3f} {u} is near lethal level ({info['lethal']} {u})."

    def analyze(self, inputs: List[SubstanceInput]):
        results = []
        overall = "Low"
        input_names = [e.name for e in inputs if e.name in self.kb]
        alerts = [r for r in INTERACTION_RULES if all(s in input_names for s in r["substances"])]

        for entry in inputs:
            name, value = entry.name, entry.value
            if name not in self.kb: continue
            info = self.kb[name]

            if value >= info["lethal"]: rule_status = "LETHAL"
            elif value >= info["toxic"]: rule_status = "TOXIC"
            elif value >= info["safe"]: rule_status = "ELEVATED"
            else: rule_status = "SAFE"

            feat = pd.DataFrame([[value, info["safe"], info["toxic"], info["lethal"]]], 
                                columns=["value", "safe", "toxic", "lethal"])
            ml_status = label_map[model.predict(feat)[0]]
            final_status = ml_status if ml_status != "SAFE" else rule_status

            results.append({
                "name": name, "value": value, "unit": info["unit"],
                "final_status": final_status, "thresholds": info,
                "explanation": self._explain(name, value, info, final_status)
            })

            if final_status in ("CRITICAL", "LETHAL", "TOXIC"): overall = "Critical"
            elif final_status in ("HIGH", "ELEVATED") and overall != "Critical": overall = "Moderate"

        if any(a["severity"] == "CRITICAL" for a in alerts): overall = "Critical"
        
        return {
            "overall_risk": overall, 
            "risk_score": {"Low": 1, "Moderate": 2, "Critical": 3}.get(overall, 1),
            "results": results, 
            "interaction_alerts": alerts
        }

engine = ToxRulesEngine(tox_dataset)

# ================================
# 4. FRONTEND HTML
# ================================
FRONTEND_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8"><title>ToxAlert UI</title>
    <link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@400;500;600&display=swap" rel="stylesheet">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
    <style>
        :root { --bg:#0d0f12; --surface:#161a21; --text:#e8eaee; --red:#e24b4a; --green:#3b9a52; --amber:#ba7517; }
        body { background:var(--bg); color:var(--text); font-family:'DM Sans', sans-serif; margin:0; display:flex; height:100vh; }
        aside { width:260px; background:var(--surface); padding:20px; border-right:1px solid rgba(255,255,255,0.1); }
        main { flex:1; padding:40px; overflow-y:auto; }
        .panel { background:var(--surface); padding:20px; border-radius:12px; margin-bottom:20px; }
        .irow { display:grid; grid-template-columns: 1fr 1fr 40px; gap:10px; margin-bottom:10px; }
        select, input { background:#1d2330; border:1px solid #333; color:white; padding:10px; border-radius:6px; }
        button { cursor:pointer; padding:10px; border-radius:6px; border:none; font-weight:bold; }
        .btn-p { background:var(--red); color:white; }
        .scard { background:var(--surface); border:1px solid #333; padding:20px; border-radius:12px; margin-bottom:10px; }
        .hidden { display:none; }
        .alert { background:rgba(226,75,74,0.1); border-left:4px solid var(--red); padding:15px; margin-bottom:10px; }
    </style>
</head>
<body>
<aside>
    <h2>ToxAlert</h2>
    <div id="sub-list" style="font-size:12px; opacity:0.7;"></div>
</aside>
<main>
    <div class="panel">
        <h3>Input Substances</h3>
        <div id="irows">
            <div class="irow" id="row-0">
                <select id="sub-0"></select>
                <input type="number" id="val-0" placeholder="Value">
                <button onclick="this.parentElement.remove()">✕</button>
            </div>
        </div>
        <button onclick="addRow()">+ Add</button>
        <button class="btn-p" onclick="run()">Analyze</button>
    </div>
    <div id="results" class="hidden">
        <h1 id="risk-header"></h1>
        <div id="alerts"></div>
        <div id="cards"></div>
        <canvas id="chart" style="max-height:300px;"></canvas>
    </div>
</main>

<script>
const SUBS = SUBSTANCES_JSON;
let chart = null;

function addRow() {
    const id = Date.now();
    const div = document.createElement('div');
    div.className = 'irow';
    div.innerHTML = <select id="sub-${id}"></select><input type="number" id="val-${id}" placeholder="Value"><button onclick="this.parentElement.remove()">✕</button>;
    document.getElementById('irows').appendChild(div);
    fill(document.getElementById(sub-${id}));
}

function fill(sel) {
    sel.innerHTML = '<option value="">Select...</option>' + Object.keys(SUBS).map(s => <option value="${s}">${s}</option>).join('');
}
fill(document.getElementById('sub-0'));

async function run() {
    const inputs = [];
    document.querySelectorAll('.irow').forEach(r => {
        const s = r.querySelector('select').value;
        const v = parseFloat(r.querySelector('input').value);
        if(s && !isNaN(v)) inputs.push({name:s, value:v});
    });

    const res = await fetch('/analyze', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify(inputs)
    });
    const data = await res.json();
    render(data);
}

const header = document.getElementById('risk-header');
header.style.color = (data.overall_risk === 'Critical') ? 'var(--red)' : 'var(--green)';

function render(data) {
    document.getElementById('results').classList.remove('hidden');
    
    // Update Risk Header Color
    const header = document.getElementById('risk-header');
    header.innerText = "Risk: " + data.overall_risk;
    header.style.color = data.overall_risk === 'Low' ? '#3b9a52' : data.overall_risk === 'Moderate' ? '#ba7517' : '#e24b4a';
    
    const alerts = document.getElementById('alerts');
    alerts.innerHTML = data.interaction_alerts.map(a => <div class="alert"><b>${a.severity}</b>: ${a.message}</div>).join('');
    
    const cards = document.getElementById('cards');
    cards.innerHTML = data.results.map(r => {
        // Color for the card text
        const color = r.final_status.includes('SAFE') ? '#3b9a52' : r.final_status.includes('ELEVATED') ? '#ba7517' : '#e24b4a';
        return `<div class="scard" style="border-left: 4px solid ${color}">
            <b style="color:${color}">${r.name}: ${r.final_status}</b><br>
            <small>${r.explanation}</small>
        </div>`;
    }).join('');

    // Dynamic Chart Colors
    const barColors = data.results.map(r => {
        if (r.final_status.includes('SAFE')) return '#3b9a52'; // Green
        if (r.final_status.includes('ELEVATED') || r.final_status.includes('MODERATE')) return '#ba7517'; // Amber
        return '#e24b4a'; // Red
    });

    if(chart) chart.destroy();
    chart = new Chart(document.getElementById('chart'), {
        type: 'bar',
        data: {
            labels: data.results.map(r => r.name),
            datasets: [{ 
                label: 'Measured Value', 
                data: data.results.map(r => r.value), 
                backgroundColor: barColors, // Now uses the dynamic colors
                borderRadius: 4
            }]
        },
        options: {
            plugins: {
                legend: { display: false }
            },
            scales: {
                y: { beginAtZero: true, ticks: { color: '#7a8494' } },
                x: { ticks: { color: '#7a8494' } }
            }
        }
    });
}
</script>
</body>
</html>"""

# ================================
# 5. FASTAPI ROUTES
# ================================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse)
def home():
    # Inject dataset and rules into the HTML template
    html = FRONTEND_HTML.replace("SUBSTANCES_JSON", json.dumps(tox_dataset))
    html = html.replace("INTERACTIONS_JSON", json.dumps(INTERACTION_RULES))
    return html

@app.post("/analyze")
async def analyze_endpoint(payload: List[SubstanceInput]):
    return engine.analyze(payload)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)