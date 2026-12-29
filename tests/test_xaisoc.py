"""
Automated tests for XAI-SOC.

Every test function is named after its ID in the Test Plan (for example test_TC_AUTH_03),
so a result can be copied straight into the execution log.

Run (after python train_model.py has created the model files):
    pytest -q
    pytest -q -m "not slow"     skip the training-pipeline tests
"""
import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import pytest
from werkzeug.security import check_password_hash

from conftest import PASSWORD, ROOT, USERNAME

FETCH = {"X-Requested-With": "fetch"}
CREDS = {"username": USERNAME, "password": PASSWORD}
ATTACK_CLASSES = (1, 2, 3)


# ------------------------------------------------------------------ helpers
def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def all_rows(A):
    with A.get_db() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM alerts ORDER BY id").fetchall()]


def add_alert(A, risk="Low", threat="Normal Activity", log_text=None, actual="Normal Activity", raw="BENIGN"):
    text = log_text if log_text is not None else json.dumps(A.pick_replay_event()[0])
    with A.get_db() as conn:
        cur = conn.execute(
            "INSERT INTO alerts (threat_type, ip_address, risk_level, timestamp, log_data, actual_label, actual_raw) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)", (threat, "10.0.0.1", risk, now_str(), text, actual, raw))
        return cur.lastrowid


def add_attack_alert(A):
    """Insert a replayed event that the model classifies as an attack; returns its alert id."""
    for _ in range(40):
        log, actual_class, raw = A.pick_replay_event(random.choice(ATTACK_CLASSES))
        class_id, _ = A.predict_threat(log)
        if class_id != 0:
            with A.get_db() as conn:
                return A.insert_alert(conn, log, actual_class, raw)[2]["id"]
    pytest.fail("the model never predicted an attack for attack events")


def bulk_insert(A, n):
    log = json.dumps(A.pick_replay_event()[0])
    rows = [("Port Scanning", "10.0.0.%d" % (i % 250 + 1), random.choice(A.RISK_ORDER), now_str(), log,
             "Port Scanning", "PortScan") for i in range(n)]
    with A.get_db() as conn:
        conn.executemany("INSERT INTO alerts (threat_type, ip_address, risk_level, timestamp, log_data, actual_label, actual_raw) "
                         "VALUES (?, ?, ?, ?, ?, ?, ?)", rows)


def event_dict(A, row):
    return {n: float(row[n]) for n in A.FEATURE_NAMES}


def level(A, name):
    return A.RISK_ORDER.index(name)


def make_old_db(path, A, n_new=3):
    """An database shaped like the first prototype: no ground-truth columns, one list-format alert."""
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE alerts (id INTEGER PRIMARY KEY AUTOINCREMENT, threat_type TEXT, ip_address TEXT, "
                 "risk_level TEXT, timestamp TEXT, log_data TEXT)")
    conn.execute("INSERT INTO alerts (threat_type, ip_address, risk_level, timestamp, log_data) VALUES (?,?,?,?,?)",
                 ("Brute Force Attack", "1.2.3.4", "High", "2026-01-01 00:00:00", "[80, 3, 150, 1, 10]"))
    for _ in range(n_new):
        conn.execute("INSERT INTO alerts (threat_type, ip_address, risk_level, timestamp, log_data) VALUES (?,?,?,?,?)",
                     ("Port Scanning", "9.9.9.9", "High", "2026-01-01 00:00:00", json.dumps(A.pick_replay_event()[0])))
    conn.commit()
    conn.close()


# ================================================================== 5.1 Authentication
def test_TC_AUTH_01_protected_page_redirects_to_login(anon):
    r = anon.get("/")
    assert r.status_code == 302 and "/login" in r.headers["Location"]


def test_TC_AUTH_02_valid_login_opens_dashboard(anon):
    r = anon.post("/login", data=CREDS)
    assert r.status_code == 302 and "login" not in r.headers["Location"]
    assert anon.get("/").status_code == 200


def test_TC_AUTH_03_wrong_password_is_rejected(anon):
    r = anon.post("/login", data={"username": USERNAME, "password": "wrong-password"})
    assert r.status_code == 200 and "Invalid credentials." in r.get_data(as_text=True)
    assert anon.get("/").status_code == 302


@pytest.mark.parametrize("target", ["https://evil.example.com", "//evil.example.com"])
def test_TC_AUTH_04_external_redirect_is_ignored(anon, target):
    r = anon.post(f"/login?next={target}", data=CREDS)
    assert r.status_code == 302 and "evil" not in r.headers["Location"]


def test_TC_AUTH_05_logout_ends_session(client):
    assert client.get("/logout").status_code == 302
    assert client.get("/").status_code == 302


def test_TC_AUTH_06_logged_in_user_skips_login_page(client):
    r = client.get("/login")
    assert r.status_code == 302 and "login" not in r.headers["Location"]


# ================================================================== 5.2 Dashboard
def test_TC_DASH_01_four_kpi_cards(A, client):
    html = client.get("/").get_data(as_text=True)
    assert client.get("/").status_code == 200
    for element in ("kpiTotal", "kpiCritical", "kpiLive", A.MODEL_INFO["accuracy"]):
        assert element in html


LEVEL_CASES = {
    "a_ten_low": (["Low"] * 10, "NORMAL"),
    "b_one_critical": (["Critical"] + ["Low"] * 9, "ELEVATED"),
    "c_three_high": (["High"] * 3 + ["Low"] * 7, "ELEVATED"),
    "d_three_critical": (["Critical"] * 3 + ["Low"] * 7, "HIGH"),
    "e_seven_high": (["High"] * 7 + ["Low"] * 3, "HIGH"),
}


@pytest.mark.parametrize("levels,expected", [pytest.param(*v, id=k) for k, v in LEVEL_CASES.items()])
def test_TC_DASH_02_threat_level(A, levels, expected):
    for lvl in levels:
        add_alert(A, risk=lvl)
    assert A.get_stats()["threat_level"]["label"] == expected


def test_TC_DASH_03_charts_and_risk_colours(client):
    html = client.get("/").get_data(as_text=True)
    for canvas in ("severityChart", "threatChart", "timelineChart"):
        assert canvas in html
    for colour in ("#10b981", "#f59e0b", "#f97316", "#ef4444"):   # Low, Medium, High, Critical
        assert colour in html


def test_TC_DASH_04_timeline_shape(A, client):
    t = client.get("/api/stats").get_json()["timeline"]
    assert len(t["labels"]) == 20
    assert set(t["series"]) == set(A.RISK_ORDER) and all(len(v) == 20 for v in t["series"].values())


def test_TC_DASH_05_top_ports(A, client):
    for _ in range(30):
        client.post("/simulate", headers=FETCH)
    ports = client.get("/api/stats").get_json()["top_ports"]
    assert 1 <= len(ports) <= 5
    counts = [p["count"] for p in ports]
    assert counts == sorted(counts, reverse=True) and ports[0]["pct"] == 100
    for p in ports:
        if p["port"] in A.SERVICE_PORTS:
            assert p["service"] == A.SERVICE_PORTS[p["port"]]


def test_TC_DASH_06_table_columns_and_verdict(A, client):
    for _ in range(10):
        client.post("/simulate", headers=FETCH)
    add_alert(A, actual=None, raw=None)                      # an alert without ground truth
    html = client.get("/").get_data(as_text=True)
    for column in ("Incident", "Threat Classification", "Source IP", "Severity", "AI Verdict", "Timestamp", "Action"):
        assert column in html
    assert "Correct" in html or "Misclassified" in html
    assert "&mdash;" in html


def test_TC_DASH_09_analyze_link_opens_investigation(client):
    alert_id = client.post("/simulate", headers=FETCH).get_json()["alert"]["id"]
    assert f"/alert/{alert_id}" in client.get("/").get_data(as_text=True)
    assert client.get(f"/alert/{alert_id}").status_code == 200


def test_TC_DASH_11_stats_endpoint_access(anon, client):
    j = client.get("/api/stats")
    assert j.status_code == 200
    for key in ("total", "critical", "by_risk", "by_threat", "live_accuracy", "timeline", "top_ports", "threat_level"):
        assert key in j.get_json()
    assert anon.get("/api/stats").status_code == 302


# ================================================================== 5.3 Simulation
def test_TC_SIM_01_inject_creates_one_complete_alert(A, client):
    r = client.post("/simulate", headers=FETCH)
    j = r.get_json()
    assert r.status_code == 200
    for key in ("status", "threat", "confidence", "actual", "correct", "alert"):
        assert key in j
    rows = all_rows(A)
    assert len(rows) == 1
    row = rows[0]
    assert set(json.loads(row["log_data"])) == set(A.FEATURE_NAMES)
    assert all(row[c] not in (None, "") for c in ("threat_type", "ip_address", "risk_level", "timestamp",
                                                   "actual_label", "actual_raw"))


def test_TC_SIM_02_class_shares_follow_weights(A):
    """Checks the selection function behind the Inject button (3,000 draws)."""
    counts = {c: 0 for c in A.CLASS_NAMES}
    for _ in range(3000):
        counts[A.pick_replay_event()[1]] += 1
    for cls, weight in A.REPLAY_WEIGHTS.items():
        assert abs(counts[cls] / 3000 - weight) < 0.12


def test_TC_SIM_03_events_come_from_the_replay_set(A, client):
    known = {tuple(round(float(x), 4) for x in row) for row in A.demo_events[A.FEATURE_NAMES].to_numpy()}
    for _ in range(30):
        client.post("/simulate", headers=FETCH)
    for row in all_rows(A):
        log = json.loads(row["log_data"])
        assert tuple(round(float(log[n]), 4) for n in A.FEATURE_NAMES) in known


def test_TC_SIM_04_ip_and_timestamp(A, client):
    for _ in range(5):
        client.post("/simulate", headers=FETCH)
    for row in all_rows(A):
        octets = row["ip_address"].split(".")
        assert len(octets) == 4 and all(1 <= int(o) <= 254 for o in octets)
        assert abs((datetime.now() - datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S")).total_seconds()) < 60


def test_TC_SIM_05_plain_requests_redirect_and_still_inject(A, client):
    r1 = client.get("/simulate")
    r2 = client.post("/simulate")
    assert r1.status_code == 302 and r2.status_code == 302
    assert len(all_rows(A)) == 2


def test_TC_SIM_11_interface_says_simulated(client):
    html = client.get("/").get_data(as_text=True)
    assert "Simulated" in html and "replayed" in html


# ================================================================== 5.4 Classification
def test_TC_CLS_01_prediction_range(A):
    for _ in range(100):
        class_id, confidence = A.predict_threat(A.pick_replay_event()[0])
        assert class_id in A.CLASS_NAMES and 0.0 <= confidence <= 1.0


def test_TC_CLS_02_feature_definition_matches_model_and_replay_file(A):
    assert len(A.FEATURE_NAMES) == 8 == A.model.n_features_in_
    assert set(A.FEATURE_NAMES) <= set(A.demo_events.columns)
    assert {"actual_class", "raw_label"} <= set(A.demo_events.columns)


# ================================================================== 5.5 Risk
def test_TC_RISK_01_normal_activity_is_low(A):
    assert A.assess_risk(A.pick_replay_event(0)[0], 0, 0.99)[0] == "Low"


def test_TC_RISK_02_levels_stay_in_range(A):
    allowed = {1: {"Medium", "High", "Critical"}, 2: {"Low", "Medium", "High"}, 3: {"Medium", "High", "Critical"}}
    for cls in ATTACK_CLASSES:
        for _, row in A.DEMO_BY_CLASS[cls].iterrows():
            assert A.assess_risk(event_dict(A, row), cls, 0.95)[0] in allowed[cls]


@pytest.mark.parametrize("cls", ATTACK_CLASSES)
def test_TC_RISK_03_packet_rate_moves_the_level(A, cls):
    pool = A.DEMO_BY_CLASS[cls]
    ref = A.RATE_REFERENCE[cls]
    if (ref == ref.min()).mean() > 0.25:
        pytest.skip("too many events share the lowest packet rate")
    low = event_dict(A, pool.loc[pool["Flow_Packets_per_s"].idxmin()])
    high = event_dict(A, pool.loc[pool["Flow_Packets_per_s"].idxmax()])
    assert level(A, A.assess_risk(high, cls, 0.95)[0]) - level(A, A.assess_risk(low, cls, 0.95)[0]) == 2


def test_TC_RISK_04_low_confidence_lowers_the_level(A):
    for _, row in A.DEMO_BY_CLASS[1].head(20).iterrows():
        event = event_dict(A, row)
        high_conf = level(A, A.assess_risk(event, 1, 0.95)[0])
        low_conf = level(A, A.assess_risk(event, 1, 0.50)[0])
        assert low_conf == max(high_conf - 1, 0)


def test_TC_RISK_05_investigation_shows_rationale(client):
    alert_id = client.post("/simulate", headers=FETCH).get_json()["alert"]["id"]
    assert "Risk rationale" in client.get(f"/alert/{alert_id}").get_data(as_text=True)


def test_TC_RISK_06_upgrade_reassesses_risk(A, tmp_path, monkeypatch):
    path = str(tmp_path / "old.db")
    make_old_db(path, A)
    monkeypatch.setattr(A, "DB_PATH", path)
    A.init_db()
    for row in all_rows(A):
        log = json.loads(row["log_data"])
        class_id, confidence = A.predict_threat(log)
        assert row["risk_level"] == A.assess_risk(log, class_id, confidence)[0]


# ================================================================== 5.6 Investigation
def test_TC_XAI_01_existing_and_unknown_alert(client):
    alert_id = client.post("/simulate", headers=FETCH).get_json()["alert"]["id"]
    assert client.get(f"/alert/{alert_id}").status_code == 200
    assert client.get("/alert/999999").status_code == 404


def test_TC_XAI_02_page_content(A, client):
    alert_id = add_attack_alert(A)
    html = client.get(f"/alert/{alert_id}").get_data(as_text=True)
    for text in (f"Incident #{alert_id}", "Model confidence", "Ground truth", "Risk rationale",
                 "MITRE ATT&amp;CK", "Recommended response", "Event telemetry"):
        assert text in html
    for label in A.FEATURE_LABELS.values():
        assert label in html


def test_TC_XAI_03_shap_values_add_up(A):
    log = A.pick_replay_event()[0]
    class_id, confidence = A.predict_threat(log)
    values = A.class_shap_values(A.to_frame(log), class_id)
    expected = np.atleast_1d(A.explainer.expected_value)[A.CLASS_INDEX[class_id]]
    assert len(values) == 8
    assert abs(float(np.sum(values)) + float(expected) - confidence) < 0.05


def test_TC_XAI_04_contributions_are_ranked(A):
    log = A.pick_replay_event()[0]
    class_id, _ = A.predict_threat(log)
    _, contributions = A.build_explanation(log, A.class_shap_values(A.to_frame(log), class_id))
    impacts = [abs(c["impact"]) for c in contributions]
    assert len(contributions) == 8 and impacts == sorted(impacts, reverse=True)


def test_TC_XAI_05_reasons_count_and_text(A):
    for _ in range(50):
        log = A.pick_replay_event()[0]
        class_id, _ = A.predict_threat(log)
        reasons, _ = A.build_explanation(log, A.class_shap_values(A.to_frame(log), class_id))
        assert 1 <= len(reasons) <= 4 and all(isinstance(r, str) and len(r) > 10 for r in reasons)


def test_TC_XAI_06_describe_feature_wording(A):
    d = A.describe_feature
    assert "unusually high" in d("Flow_Packets_per_s", 200, 100) and "2.0x" in d("Flow_Packets_per_s", 200, 100)
    assert "close to the normal-traffic median" in d("Flow_Packets_per_s", 100, 100)
    assert "unusually low" in d("Flow_Packets_per_s", 50, 100)
    assert "SSH" in d("Destination_Port", 22, 80)
    assert "in line with normal traffic" in d("SYN_Flag_Count", 0, 0)
    assert "whereas normal traffic typically shows" in d("SYN_Flag_Count", 5, 0)


def test_TC_XAI_07_old_format_alert_is_handled(A, client):
    alert_id = add_alert(A, log_text="[1, 2, 3, 4, 5]")
    r = client.get(f"/alert/{alert_id}")
    assert r.status_code == 302
    assert "older model version" in client.get(f"/alert/{alert_id}", follow_redirects=True).get_data(as_text=True)


def test_TC_XAI_08_explanation_is_repeatable(A, client):
    alert_id = add_attack_alert(A)
    assert client.get(f"/alert/{alert_id}").data == client.get(f"/alert/{alert_id}").data


def test_TC_XAI_09_ground_truth_comparison(client):
    alert_id = client.post("/simulate", headers=FETCH).get_json()["alert"]["id"]
    html = client.get(f"/alert/{alert_id}").get_data(as_text=True)
    assert "Ground truth" in html and ("AI verdict correct" in html or "AI verdict differs" in html)


# ================================================================== 5.7 Performance and overview pages
def test_TC_PERF_01_metrics_are_shown(A, client):
    r = client.get("/performance")
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    assert f"{A.metrics['accuracy'] * 100:.2f}%" in html
    assert "Training configuration" in html and "Macro F1" in html


def test_TC_PERF_02_class_table_and_matrix(A, client):
    html = client.get("/performance").get_data(as_text=True)
    for name in A.CLASS_NAMES.values():
        assert name in html
    assert "Confusion matrix" in html and html.count("rounded-lg px-2 py-3") == 16


def test_TC_DOC_01_overview_page(client):
    r = client.get("/about")
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    for text in ("How risk levels are assigned", "Scope and limitations", "replayed", "placeholders"):
        assert text in html


# ================================================================== 5.9 Data management
def test_TC_DATA_01_stored_row_is_complete(A, client):
    client.post("/simulate", headers=FETCH)
    row = all_rows(A)[0]
    assert isinstance(json.loads(row["log_data"]), dict) and all(v not in (None, "") for v in row.values())


def test_TC_DATA_02_new_database_gets_three_seed_alerts(A, tmp_path, monkeypatch):
    monkeypatch.setattr(A, "DB_PATH", str(tmp_path / "new.db"))
    A.init_db()
    rows = all_rows(A)
    assert len(rows) == 3
    assert {r["actual_label"] for r in rows} == {"Brute Force Attack", "Port Scanning", "Suspicious Attack"}


def test_TC_DATA_03_old_database_is_upgraded(A, tmp_path, monkeypatch):
    path = str(tmp_path / "old.db")
    make_old_db(path, A)
    monkeypatch.setattr(A, "DB_PATH", path)
    A.init_db()
    with A.get_db() as conn:
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(alerts)")}
        version = conn.execute("PRAGMA user_version").fetchone()[0]
    rows = all_rows(A)
    assert {"actual_label", "actual_raw"} <= columns and version == 2
    assert len(rows) == 3 and all(not r["log_data"].startswith("[") for r in rows)


@pytest.mark.parametrize("url", ["/alert/1%20OR%201=1", "/alert/abc"])
def test_TC_DATA_04_non_numeric_alert_id(client, url):
    assert client.get(url).status_code == 404


# ================================================================== 5.10 Security
def test_TC_SEC_01_password_is_hashed(A):
    assert A.ADMIN_PASSWORD_HASH != PASSWORD and ":" in A.ADMIN_PASSWORD_HASH
    assert check_password_hash(A.ADMIN_PASSWORD_HASH, PASSWORD)
    assert not check_password_hash(A.ADMIN_PASSWORD_HASH, PASSWORD + "x")


@pytest.mark.parametrize("route", ["/", "/api/stats", "/simulate", "/alert/1", "/performance", "/about", "/logout"])
def test_TC_SEC_02_protected_routes_need_login(anon, route):
    r = anon.get(route)
    assert r.status_code == 302 and "login" in r.headers["Location"]


def test_TC_SEC_03_no_eval_or_exec_in_application():
    source = open(os.path.join(ROOT, "app.py"), encoding="utf-8").read()
    assert not re.search(r"\b(eval|exec)\s*\(", source)


def test_TC_SEC_04_markup_is_escaped(A, client):
    markup = "<script>alert(1)</script>"
    alert_id = add_alert(A, threat=markup)
    for url in ("/", f"/alert/{alert_id}"):
        html = client.get(url).get_data(as_text=True)
        assert markup not in html


# ================================================================== 5.11 Non-functional (timing)
def test_TC_NFR_01_dashboard_with_1000_alerts(A, client):
    bulk_insert(A, 1000)
    start = time.perf_counter()
    r = client.get("/")
    assert r.status_code == 200 and time.perf_counter() - start < 1.0


def test_TC_NFR_02_inject_time(client):
    client.post("/simulate", headers=FETCH)                   # warm-up
    start = time.perf_counter()
    assert client.post("/simulate", headers=FETCH).status_code == 200
    assert time.perf_counter() - start < 2.0


def test_TC_NFR_03_investigation_time(A, client):
    alert_id = add_attack_alert(A)
    client.get(f"/alert/{alert_id}")                          # warm-up
    start = time.perf_counter()
    assert client.get(f"/alert/{alert_id}").status_code == 200
    assert time.perf_counter() - start < 3.0


def test_TC_NFR_04_stats_with_10000_alerts(A, client):
    bulk_insert(A, 10000)
    start = time.perf_counter()
    r = client.get("/api/stats")
    assert r.status_code == 200 and time.perf_counter() - start < 0.5
    assert r.get_json()["total"] == 10000


# ================================================================== 5.12 Model quality
def test_TC_MDL_01_quality_targets(A):
    m = A.metrics
    attack_names = [A.CLASS_NAMES[c] for c in ATTACK_CLASSES]
    assert m["accuracy"] >= 0.95
    assert m["report"]["macro avg"]["f1-score"] >= 0.85
    assert all(m["report"][n]["recall"] >= 0.90 for n in attack_names)
    assert m["accuracy"] - m["majority_baseline"] >= 0.10


# ================================================================== 5.8 Training pipeline (slow)
def make_csvs(folder):
    """Small synthetic CICIDS-style files: Latin-1 label, inf/NaN values, duplicates, one file with missing columns."""
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(0)
    cols = [" Destination Port", " Flow Duration", " Total Fwd Packets", " Total Backward Packets", "Flow Bytes/s",
            " Flow Packets/s", " SYN Flag Count", " Average Packet Size", " Label"]

    def make(label, n):
        if label == "BENIGN":
            port = rng.choice([80, 443, 53, 8080], n); dur = rng.lognormal(11, 2, n)
            f = rng.integers(1, 20, n); b = rng.integers(1, 20, n); syn = rng.choice([0, 1], n, p=[.8, .2])
        elif label in ("FTP-Patator", "SSH-Patator"):
            port = np.full(n, 21 if label[0] == "F" else 22); dur = rng.lognormal(9, 1, n)
            f = rng.integers(5, 15, n); b = rng.integers(4, 12, n); syn = rng.choice([0, 1], n)
        elif label == "PortScan":
            port = rng.integers(1, 65000, n); dur = rng.lognormal(4, 1, n)
            f = rng.integers(1, 3, n); b = rng.integers(0, 2, n); syn = np.ones(n, int)
        else:
            port = np.full(n, 80); dur = rng.lognormal(12, 1, n)
            f = rng.integers(2, 8, n); b = rng.integers(0, 6, n); syn = rng.choice([0, 1], n, p=[.7, .3])
        size = rng.normal(60 if label == "PortScan" else 300, 30, n).clip(0)
        total = f + b
        return pd.DataFrame({cols[0]: port, cols[1]: dur, cols[2]: f, cols[3]: b,
                             cols[4]: size * total / (dur / 1e6 + 1e-6), cols[5]: total / (dur / 1e6 + 1e-6),
                             cols[6]: syn, cols[7]: size, cols[8]: label})

    rows = 0
    for name, parts, enc in (("monday.csv", [("BENIGN", 3000)], "utf-8"),
                             ("friday.csv", [("BENIGN", 1500), ("PortScan", 1500), ("DDoS", 1200),
                                             ("FTP-Patator", 400), ("SSH-Patator", 300),
                                             ("Web Attack \u2013 Brute Force", 200)], "cp1252")):
        df = pd.concat([make(l, n) for l, n in parts], ignore_index=True)
        df.loc[df.sample(20, random_state=1).index, "Flow Bytes/s"] = np.inf
        df.loc[df.sample(20, random_state=2).index, " Flow Packets/s"] = np.nan
        df = pd.concat([df, df.head(50)], ignore_index=True)       # duplicates
        df.to_csv(os.path.join(folder, name), index=False, encoding=enc)
        rows += len(df)
    pd.DataFrame({" Destination Port": [80], " Label": ["BENIGN"]}).to_csv(os.path.join(folder, "bad.csv"), index=False)
    return rows


def run_pipeline(workdir, *args):
    return subprocess.run([sys.executable, "train_model.py", *args], cwd=workdir, capture_output=True,
                          text=True, timeout=900)


def prepare_workdir(path):
    os.makedirs(path, exist_ok=True)
    for name in ("train_model.py", "features.py"):
        shutil.copy(os.path.join(ROOT, name), path)
    return str(path)


def load_outputs(workdir):
    with open(os.path.join(workdir, "model_metrics.json"), encoding="utf-8") as fh:
        metrics = json.load(fh)
    return metrics, pd.read_csv(os.path.join(workdir, "demo_events.csv")), os.path.join(workdir, "threat_model.pkl")


@pytest.fixture(scope="module")
def pipe_a(tmp_path_factory):
    """CSV files sit in a sub-folder of the project folder."""
    work = prepare_workdir(tmp_path_factory.mktemp("pipe_a"))
    rows = make_csvs(os.path.join(work, "Datasets"))
    result = run_pipeline(work)
    return {"dir": work, "result": result, "input_rows": rows - 1}


@pytest.fixture(scope="module")
def pipe_b(tmp_path_factory):
    """CSV files are elsewhere and the folder is passed as an argument."""
    work = prepare_workdir(tmp_path_factory.mktemp("pipe_b"))
    elsewhere = str(tmp_path_factory.mktemp("elsewhere"))
    make_csvs(elsewhere)
    return {"dir": work, "elsewhere": elsewhere, "result": run_pipeline(work, elsewhere)}


@pytest.fixture(scope="module")
def pipe_none(tmp_path_factory):
    return {"result": run_pipeline(prepare_workdir(tmp_path_factory.mktemp("pipe_none")))}


@pytest.mark.slow
def test_TC_TRN_01_csv_discovery(pipe_a, pipe_b, pipe_none):
    assert pipe_a["result"].returncode == 0 and "Searching in" in pipe_a["result"].stdout
    assert pipe_b["result"].returncode == 0 and pipe_b["elsewhere"] in pipe_b["result"].stdout
    assert pipe_none["result"].returncode != 0 and "No CSV files found" in pipe_none["result"].stdout


@pytest.mark.slow
def test_TC_TRN_02_encoding_and_missing_columns(pipe_a):
    out = pipe_a["result"].stdout
    assert "Processed: monday.csv" in out and "Processed: friday.csv" in out
    assert "skipping bad.csv" in out and "missing columns" in out


@pytest.mark.slow
def test_TC_TRN_03_invalid_and_duplicate_rows_removed(pipe_a):
    metrics, _, _ = load_outputs(pipe_a["dir"])
    assert metrics["n_total"] < pipe_a["input_rows"]


def test_TC_TRN_04_label_mapping():
    import train_model
    expected = {"BENIGN": 0, "FTP-Patator": 1, "SSH-Patator": 1, "Web Attack - Brute Force": 1, "PortScan": 2,
                "DDoS": 3, "DoS Hulk": 3, "Bot": 3, "Infiltration": 3, "Heartbleed": 3}
    assert {k: train_model.map_label(k) for k in expected} == expected


@pytest.mark.slow
def test_TC_TRN_05_model_settings_and_split(pipe_a):
    metrics, _, model_path = load_outputs(pipe_a["dir"])
    params = joblib.load(model_path).get_params()
    assert params["n_estimators"] == 100 and params["max_depth"] == 16
    assert params["min_samples_leaf"] == 2 and params["class_weight"] == "balanced_subsample"
    assert metrics["n_train"] + metrics["n_test"] == metrics["n_total"]
    assert 0.19 <= metrics["n_test"] / metrics["n_total"] <= 0.21


@pytest.mark.slow
def test_TC_TRN_06_metrics_and_replay_files(pipe_a):
    metrics, demo, _ = load_outputs(pipe_a["dir"])
    for key in ("accuracy", "majority_baseline", "report", "confusion_matrix", "feature_importance", "baseline"):
        assert key in metrics
    sys.path.insert(0, ROOT)
    from features import FEATURE_NAMES
    assert all(n in metrics["baseline"] and "benign_median" in metrics["baseline"][n] for n in FEATURE_NAMES)
    assert set(FEATURE_NAMES) | {"actual_class", "raw_label"} <= set(demo.columns)
    assert demo["actual_class"].value_counts().max() <= 300


@pytest.mark.slow
def test_TC_TRN_07_global_shap(pipe_a):
    metrics, _, _ = load_outputs(pipe_a["dir"])
    shap_values = metrics["global_shap"]
    assert shap_values == {} or (len(shap_values) == 8 and all(v >= 0 for v in shap_values.values()))


@pytest.mark.slow
def test_TC_TRN_08_training_is_repeatable(pipe_a, pipe_b):
    a, _, _ = load_outputs(pipe_a["dir"])
    b, _, _ = load_outputs(pipe_b["dir"])
    assert a["accuracy"] == b["accuracy"] and a["confusion_matrix"] == b["confusion_matrix"]
