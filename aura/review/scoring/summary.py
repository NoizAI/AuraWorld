"""Equal-case aggregation, shared by epoch, training diagnostic and inference reports."""
from ...core import require


def summarize(records):
    """Caller supplies all expected results, including pending/failed placeholders.

    Technical failures are excluded from quality averages and exposed as counts.
    Different rubric revisions or fixture/real results cannot be averaged together.
    """
    rows = list(records)
    require(all(r.get("status") in ("SCORED", "FAILED", "PENDING", "UNCERTAIN") for r in rows),
            "Unknown scoring status")
    scored = [r for r in rows if r["status"] == "SCORED"]
    judged = scored
    require(len({(r["rubric"], r["rubric_sha256"]) for r in judged}) <= 1,
            "Cannot aggregate different scoring rubrics")
    require(len({r.get("real_model") for r in judged}) <= 1, "Cannot mix fixture and real model scores")
    require(len({r.get("evaluator_profile_sha256") for r in judged}) <= 1,
            "Cannot aggregate different evaluator profiles")
    values = sorted(r["score"] for r in scored)
    dimensions = {}
    for row in judged:
        for name, value in row["dimensions"].items():
            if value["score"] is not None:
                dimensions.setdefault(name, []).append(value["score"])
    # Linear interpolation avoids a large step in small held-out sets.
    position = (len(values) - 1) * 0.1
    low = int(position) if values else 0
    high = min(low + 1, len(values) - 1)
    p10 = values[low] + (values[high] - values[low]) * (position - low) if values else None
    return {"rubric": judged[0]["rubric"] if judged else None,
            "expected": len(rows), "scored": len(scored),
            "complete": bool(rows) and len(rows) == len(scored),
            "status_counts": {status: sum(r["status"] == status for r in rows)
                              for status in ("SCORED", "FAILED", "PENDING", "UNCERTAIN")},
            "score": round(sum(values) / len(values), 4) if values else None,
            "p10": round(p10, 4) if p10 is not None else None,
            "dimensions": {name: {"score": round(sum(v) / len(v), 4), "applicable_cases": len(v)}
                           for name, v in dimensions.items()},
            "critical_defects": sum(d["severity"] == "critical" for r in judged for d in r["defects"])}
