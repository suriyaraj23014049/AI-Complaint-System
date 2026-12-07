import sqlite3
import config
from datetime import datetime, timedelta
from math import cos, sin, pi

from sentence_transformers import util

from ai.predict import embed_texts
from utils.notify import send_notification

# ---- Tunable detection settings (be ready to explain these in your viva) ----
SIMILARITY_THRESHOLD = 0.60   # how alike two complaints must be to be linked
MIN_PEOPLE = 3                # how many DIFFERENT people must report the issue
WINDOW_DAYS = 7               # only look at complaints from the last N days


def _load_candidates(window_days):
    cutoff = datetime.now() - timedelta(days=window_days)

    with config.db() as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("""
        SELECT id, name, complaint, category, priority, status,
               assigned_to, created_at, is_anonymous
        FROM complaints
        WHERE status != 'Archived' AND created_at IS NOT NULL
    """).fetchall()

    items = []
    for r in rows:
        try:
            created = datetime.strptime(r["created_at"], "%Y-%m-%d %H:%M")
        except ValueError:
            continue
        if created >= cutoff:
            items.append(dict(r))
    return items


def _build_svg(members, items, sims, threshold):
    size = 160
    cx = cy = size / 2
    radius = 58
    k = len(members)

    pos = {}
    for n, m in enumerate(members):
        angle = 2 * pi * n / k - pi / 2
        pos[m] = (cx + radius * cos(angle), cy + radius * sin(angle))

    parts = [f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" xmlns="http://www.w3.org/2000/svg">']

    for a in range(k):
        for b in range(a + 1, k):
            i, j = members[a], members[b]
            if sims[i][j] >= threshold:
                x1, y1 = pos[i]
                x2, y2 = pos[j]
                strength = min(1.0, (sims[i][j] - threshold) / (1 - threshold))
                opacity = round(0.25 + 0.75 * strength, 2)
                parts.append(
                    f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                    f'stroke="#2454FF" stroke-width="1.5" opacity="{opacity}"/>'
                )

    colors = {"High": "#E5484D", "Medium": "#F5A524", "Low": "#12B76A"}
    for m in members:
        x, y = pos[m]
        color = colors.get(items[m]["priority"], "#5B6472")
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{color}" stroke="white" stroke-width="2"/>')
        parts.append(
            f'<text x="{x:.1f}" y="{y + 3:.1f}" font-size="8" font-weight="700" '
            f'text-anchor="middle" fill="white">{items[m]["id"]}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def detect_hotspots(window_days=WINDOW_DAYS, threshold=SIMILARITY_THRESHOLD, min_people=MIN_PEOPLE):
    items = _load_candidates(window_days)
    n = len(items)

    if n < min_people:
        return []

    embeddings = embed_texts([i["complaint"] for i in items])
    sims = util.cos_sim(embeddings, embeddings).tolist()

    # Union-find: link complaints in the same category that are similar enough
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if items[i]["category"] == items[j]["category"] and sims[i][j] >= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups = {}
    for idx in range(n):
        groups.setdefault(find(idx), []).append(idx)

    hotspots = []

    for members in groups.values():
        if len(members) < min_people:
            continue

        # Count distinct people; each anonymous complaint counts as its own person
        people = set()
        for m in members:
            if items[m]["is_anonymous"]:
                people.add(f"anon-{items[m]['id']}")
            else:
                people.add(items[m]["name"].strip().lower())

        if len(people) < min_people:
            continue

        avg_sim = {}
        for m in members:
            others = [sims[m][o] for o in members if o != m]
            avg_sim[m] = sum(others) / len(others)
        medoid = max(members, key=lambda m: avg_sim[m])

        pair_vals = [sims[a][b] for x, a in enumerate(members) for b in members[x + 1:]]
        cohesion = sum(pair_vals) / len(pair_vals)

        tickets = sorted(
            [{
                "id": items[m]["id"],
                "complaint": items[m]["complaint"],
                "priority": items[m]["priority"],
                "status": items[m]["status"],
                "assigned_to": items[m]["assigned_to"],
                "created_at": items[m]["created_at"],
            } for m in members],
            key=lambda t: t["created_at"]
        )

        hotspots.append({
            "category": items[members[0]]["category"],
            "count": len(members),
            "people": len(people),
            "severity": "Critical" if len(people) >= 5 else "Elevated",
            "representative": items[medoid]["complaint"],
            "cohesion": cohesion,
            "first_seen": tickets[0]["created_at"],
            "last_seen": tickets[-1]["created_at"],
            "svg": _build_svg(members, items, sims, threshold),
            "tickets": tickets,
        })

    hotspots.sort(key=lambda h: h["people"], reverse=True)
    return hotspots


def scan_and_escalate():
    """Find hotspots and raise every still-pending ticket inside them to High."""
    found = detect_hotspots()
    escalated = 0

    notices = []

    with config.db() as connection:
        cursor = connection.cursor()
        for h in found:
            for t in h["tickets"]:
                if t["status"] == "Pending" and t["priority"] != "High":
                    cursor.execute("UPDATE complaints SET priority='High' WHERE id=?", (t["id"],))
                    escalated += 1
                    if t["assigned_to"] and t["assigned_to"] != "Not Available":
                        notices.append((
                            t["assigned_to"],
                            "Complaint escalated: recurring issue",
                            f"Complaint C{t['id']:03d} is part of a recurring {h['category']} issue "
                            f"reported by {h['people']} people and is now High priority."
                        ))

    for notice in notices:
        send_notification(*notice)

    return found, escalated