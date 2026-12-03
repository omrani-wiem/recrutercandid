"""
Stocke les avis du recruteur sur les candidats pour recalibrer le score
(voir offline_update dans scoring_model.py).

Minimisation : le journal ne contient plus le nom du candidat, seulement un identifiant
interne (candidate_id), ce qui permet de supprimer les avis d'un candidat sur demande.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from datetime import datetime, timezone

# Même dossier que les autres données, exclu du dépôt via .gitignore (data/).
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FEEDBACK_LOG_PATH = DATA_DIR / "feedback_log.jsonl"


def append_feedback(
    features: dict,
    reward: float,
    candidate_id: str,
    job_id: str,
    job_title: str = "",
) -> None:
    """Enregistre un avis recruteur (reward=1.0 si le candidat était pertinent, 0.0 sinon)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "features": features,
        "reward": reward,
        "candidate_id": candidate_id,
        "job_id": job_id,
        "job_title": job_title,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with FEEDBACK_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_feedback_log() -> list[dict]:
    """Charge tous les avis enregistrés."""
    if not FEEDBACK_LOG_PATH.exists():
        return []
    entries = []
    with FEEDBACK_LOG_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def delete_feedback(candidate_id: str, job_id: str | None = None) -> int:
    """
    Supprime les avis d'un candidat (droit à l'effacement), ou seulement ceux d'un
    couple candidat-offre si job_id est fourni. Renvoie le nombre de lignes supprimées.
    Réécriture atomique : le fichier n'est jamais laissé à moitié écrit.
    """
    entries = load_feedback_log()
    kept = [
        e for e in entries
        if not (
            e.get("candidate_id") == candidate_id
            and (job_id is None or e.get("job_id") == job_id)
        )
    ]
    removed = len(entries) - len(kept)
    if removed == 0:
        return 0

    tmp_path = FEEDBACK_LOG_PATH.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for e in kept:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    os.replace(tmp_path, FEEDBACK_LOG_PATH)
    return removed


def clear_feedback_log() -> None:
    """Vide entièrement le journal."""
    if FEEDBACK_LOG_PATH.exists():
        FEEDBACK_LOG_PATH.unlink()