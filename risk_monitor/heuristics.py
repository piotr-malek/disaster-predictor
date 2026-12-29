"""Pure helpers for ranking, selection and labels (unit-testable)."""

from __future__ import annotations

from typing import Dict, List, Optional

from risk_monitor.config import ELEVATED, HAZARDS, RISK_LABELS


def lead_hazard(scores: Dict[str, int]) -> Optional[str]:
    """Hazard with the highest elevated score; ties go to the earlier one in HAZARDS."""
    elevated = [h for h in HAZARDS if scores.get(h, 0) >= ELEVATED]
    return max(elevated, key=lambda h: scores[h], default=None)


def rank_regions(scores_by_region: Dict[str, Dict[str, int]], hazard: Optional[str] = None) -> List[str]:
    """Regions with an elevated score, worst first; one hazard's score leads when given."""
    def sort_key(region: str):
        s = scores_by_region[region]
        lead = s.get(hazard, 0) if hazard else 0
        return (-lead, -sum(s.values()), [-s.get(h, 0) for h in HAZARDS], region)

    kept = [
        r for r, s in scores_by_region.items()
        if (s.get(hazard, 0) if hazard else max(s.values(), default=0)) >= ELEVATED
    ]
    return sorted(kept, key=sort_key)


def change_label(current: int, previous: Optional[int]) -> str:
    if previous is None or current == previous:
        return ""
    direction = "up" if current > previous else "down"
    return f"{direction} from {RISK_LABELS[previous].lower()}"


def as_sentence(text: Optional[str]) -> str:
    text = (text or "").strip()
    return text[:1].upper() + text[1:] + ("" if not text or text[-1] in ".!?" else ".")


def nearest_region(lat: float, lon: float, regions: list) -> Optional[str]:
    """regions: iterable of dicts with lat, lon, region."""
    if lat is None or lon is None or not regions:
        return None
    return min(regions, key=lambda r: (r["lat"] - lat) ** 2 + (r["lon"] - lon) ** 2)["region"]
