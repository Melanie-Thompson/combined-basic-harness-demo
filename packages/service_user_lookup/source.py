def service_user_lookup(query: str) -> str:
    import urllib.request
    import json
    from difflib import SequenceMatcher

    import os
    base = os.environ.get("WASHROOM_API_URL", "http://localhost:8001")
    url = f"{base}/v1/service-users?is_active=true"

    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            users = json.loads(resp.read())
    except Exception as e:
        return f"error: could not reach washroom products API: {e}"

    if not users:
        return "No active service users found."

    q = query.strip().lower()

    if not q or q in ("all", "list", "list all", "*"):
        lines = ["Active service users:"]
        for u in users:
            budget = u["budget_pence"] / 100
            spent = u["spent_pence"] / 100
            remaining = budget - spent
            lines.append(
                f"  - {u['first_name']} {u['last_name']} — room {u['room_number']}, "
                f"ID: {u['id']}, budget £{budget:.2f} (remaining £{remaining:.2f})"
            )
        return "\n".join(lines)

    # Direct room number match
    for u in users:
        room = str(u.get("room_number", "")).lower()
        if q == room or q == f"room {room}" or q.replace("room ", "") == room:
            budget = u["budget_pence"] / 100
            spent = u["spent_pence"] / 100
            remaining = budget - spent
            return (
                f"Service user found:\n"
                f"  Name: {u['first_name']} {u['last_name']}\n"
                f"  Room: {u['room_number']}\n"
                f"  ID: {u['id']}\n"
                f"  Budget: £{budget:.2f} (spent £{spent:.2f}, remaining £{remaining:.2f})"
            )

    # Fuzzy name match
    scored = []
    for u in users:
        full_name = f"{u.get('first_name', '')} {u.get('last_name', '')}".lower()
        first = u.get("first_name", "").lower()
        last = u.get("last_name", "").lower()
        ratio = max(
            SequenceMatcher(None, q, full_name).ratio(),
            SequenceMatcher(None, q, first).ratio(),
            SequenceMatcher(None, q, last).ratio(),
        )
        if q in full_name:
            ratio = max(ratio, 0.8)
        scored.append((ratio, u))

    scored.sort(key=lambda x: x[0], reverse=True)

    if scored[0][0] < 0.4:
        lines = ["No matching service user found. Active users:"]
        for _, u in scored[:5]:
            lines.append(f"  - {u['first_name']} {u['last_name']} (room {u['room_number']})")
        return "\n".join(lines)

    matches = [(s, u) for s, u in scored if s >= 0.4]
    lines = []
    for score, u in matches[:3]:
        budget = u["budget_pence"] / 100
        spent = u["spent_pence"] / 100
        remaining = budget - spent
        lines.append(
            f"  {u['first_name']} {u['last_name']} — room {u['room_number']}, "
            f"ID: {u['id']}, budget £{budget:.2f} (remaining £{remaining:.2f})"
        )

    if len(matches) == 1:
        return f"Service user found:\n{lines[0]}"
    return f"Multiple matches ({len(matches)}):\n" + "\n".join(lines)
