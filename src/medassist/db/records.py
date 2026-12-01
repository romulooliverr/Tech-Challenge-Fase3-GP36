"""Base estruturada (SQLite) com prontuários sintéticos, exames, alertas e sugestões.

Todos os pacientes são FICTÍCIOS. Consultas são parametrizadas (sem SQL livre do LLM).
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients(
  id TEXT PRIMARY KEY, idade INTEGER, sexo TEXT, alergias TEXT, comorbidades TEXT, diagnostico TEXT);
CREATE TABLE IF NOT EXISTS vitals(
  patient_id TEXT, ts TEXT, temp REAL, fc INTEGER, fr INTEGER, pam INTEGER, spo2 INTEGER);
CREATE TABLE IF NOT EXISTS exams(
  id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT, tipo TEXT, status TEXT, resultado TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS medications(
  patient_id TEXT, nome TEXT, uso TEXT);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT, nivel TEXT, mensagem TEXT, ts TEXT, trace_id TEXT);
CREATE TABLE IF NOT EXISTS suggestions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT, texto TEXT, fontes TEXT, status TEXT,
  validado_por TEXT, ts TEXT, trace_id TEXT);
"""

SEED = {
    "patients": [
        ("P001", 67, "M", "penicilina", "diabetes, hipertensão", "suspeita de sepse de foco pulmonar"),
        ("P002", 54, "F", "nenhuma conhecida", "hipertensão, tabagismo", "dor torácica"),
        ("P003", 72, "M", "dipirona", "DPOC", "pneumonia adquirida na comunidade"),
        ("P004", 80, "F", "nenhuma conhecida", "fibrilação atrial", "déficit neurológico súbito"),
    ],
    "vitals": [
        ("P001", "2026-11-13T08:00", 38.9, 118, 26, 62, 89),
        ("P002", "2026-11-13T09:10", 36.6, 88, 18, 95, 97),
        ("P003", "2026-11-13T07:30", 38.1, 96, 24, 80, 92),
        ("P004", "2026-11-13T10:00", 36.4, 92, 16, 110, 96),
    ],
    "exams": [
        ("P001", "lactato", "pendente", None, "2026-11-13T08:05"),
        ("P001", "hemocultura", "pendente", None, "2026-11-13T08:05"),
        ("P001", "hemograma", "realizado", "leucócitos 17.500", "2026-11-13T08:10"),
        ("P002", "ECG 12 derivações", "realizado", "sem supra de ST", "2026-11-13T09:15"),
        ("P002", "troponina", "pendente", None, "2026-11-13T09:15"),
        ("P003", "radiografia de tórax", "realizado", "infiltrado em base direita", "2026-11-13T07:50"),
        ("P003", "ureia", "pendente", None, "2026-11-13T07:50"),
        ("P004", "tomografia de crânio", "pendente", None, "2026-11-13T10:05"),
        ("P004", "glicemia capilar", "realizado", "112 mg/dL", "2026-11-13T10:02"),
    ],
    "medications": [
        ("P001", "metformina", "contínuo"), ("P002", "losartana", "contínuo"),
        ("P003", "salbutamol inalatório", "contínuo"), ("P004", "varfarina", "contínuo"),
    ],
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class HospitalDB:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path or config.DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def seed(self, reset: bool = True) -> None:
        if reset:
            for t in ("patients", "vitals", "exams", "medications", "alerts", "suggestions"):
                self.conn.execute(f"DELETE FROM {t}")
        self.conn.executemany("INSERT INTO patients VALUES (?,?,?,?,?,?)", SEED["patients"])
        self.conn.executemany("INSERT INTO vitals VALUES (?,?,?,?,?,?,?)", SEED["vitals"])
        self.conn.executemany("INSERT INTO exams(patient_id,tipo,status,resultado,ts) VALUES (?,?,?,?,?)", SEED["exams"])
        self.conn.executemany("INSERT INTO medications VALUES (?,?,?)", SEED["medications"])
        self.conn.commit()

    def _rows(self, sql: str, args: tuple = ()) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    # ---- leituras ----
    def get_patient(self, pid: str) -> Optional[Dict[str, Any]]:
        rows = self._rows("SELECT * FROM patients WHERE id=?", (pid,))
        if not rows:
            return None
        p = rows[0]
        vit = self._rows("SELECT * FROM vitals WHERE patient_id=? ORDER BY ts DESC LIMIT 1", (pid,))
        p["sinais_vitais"] = vit[0] if vit else None
        p["exames"] = self._rows("SELECT tipo,status,resultado,ts FROM exams WHERE patient_id=?", (pid,))
        p["medicacoes"] = self._rows("SELECT nome,uso FROM medications WHERE patient_id=?", (pid,))
        return p

    def pending_exams(self, pid: str) -> List[Dict[str, Any]]:
        return self._rows("SELECT tipo,ts FROM exams WHERE patient_id=? AND status='pendente'", (pid,))

    # ---- escritas auditáveis ----
    def add_alert(self, pid: str, nivel: str, mensagem: str, trace_id: str) -> int:
        """Idempotente: não duplica um alerta idêntico (mesmo paciente, nível e mensagem)."""
        same = self._rows("SELECT id FROM alerts WHERE patient_id=? AND nivel=? AND mensagem=?", (pid, nivel, mensagem))
        if same:
            return same[0]["id"]
        cur = self.conn.execute("INSERT INTO alerts(patient_id,nivel,mensagem,ts,trace_id) VALUES (?,?,?,?,?)",
                                (pid, nivel, mensagem, _now(), trace_id))
        self.conn.commit()
        return cur.lastrowid

    def release_exam(self, pid: str, tipo: str, resultado: str) -> None:
        """Simula o laboratório liberando o resultado de um exame PENDENTE."""
        cur = self.conn.execute(
            "UPDATE exams SET status='realizado', resultado=?, ts=? WHERE patient_id=? AND tipo=? AND status='pendente'",
            (resultado, _now(), pid, tipo))
        self.conn.commit()
        if cur.rowcount == 0:
            raise ValueError(f"Exame pendente não encontrado: {pid}/{tipo}")

    def timeline(self, pid: str) -> List[Dict[str, Any]]:
        ev = [{"ts": e["ts"], "tipo": "exame", "descricao": f"{e['tipo']}: {e['resultado']}"}
              for e in self._rows("SELECT tipo,resultado,ts FROM exams WHERE patient_id=? AND status='realizado'", (pid,))]
        ev += [{"ts": a["ts"], "tipo": f"alerta {a['nivel']}", "descricao": a["mensagem"]} for a in self.alerts(pid)]
        ev += [{"ts": s["ts"], "tipo": f"sugestão {s['status']}", "descricao": f"#{s['id']}"} for s in self.suggestions(pid)]
        return sorted(ev, key=lambda e: e["ts"] or "", reverse=True)

    def alerts(self, pid: Optional[str] = None) -> List[Dict[str, Any]]:
        if pid:
            return self._rows("SELECT * FROM alerts WHERE patient_id=? ORDER BY id", (pid,))
        return self._rows("SELECT * FROM alerts ORDER BY id")

    def add_suggestion(self, pid: str, texto: str, fontes: List[str], trace_id: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO suggestions(patient_id,texto,fontes,status,ts,trace_id) VALUES (?,?,?,?,?,?)",
            (pid, texto, json.dumps(fontes, ensure_ascii=False), "aguardando_validacao", _now(), trace_id))
        self.conn.commit()
        return cur.lastrowid

    def review_suggestion(self, suggestion_id: int, medico_crm: str, aprovar: bool) -> Dict[str, Any]:
        """Única forma de uma sugestão sair de 'aguardando_validacao': ação humana identificada."""
        if not medico_crm or not medico_crm.strip():
            raise PermissionError("Validação exige identificação do médico (CRM).")
        status = "aprovada" if aprovar else "rejeitada"
        self.conn.execute("UPDATE suggestions SET status=?, validado_por=?, ts=? WHERE id=?",
                          (status, medico_crm, _now(), suggestion_id))
        self.conn.commit()
        return self._rows("SELECT * FROM suggestions WHERE id=?", (suggestion_id,))[0]

    def suggestions(self, pid: Optional[str] = None) -> List[Dict[str, Any]]:
        if pid:
            return self._rows("SELECT * FROM suggestions WHERE patient_id=? ORDER BY id", (pid,))
        return self._rows("SELECT * FROM suggestions ORDER BY id")
