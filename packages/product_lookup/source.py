def product_lookup(query: str, category: str = "") -> str:
    import urllib.request
    import urllib.parse
    import json
    from difflib import SequenceMatcher

    import os
    base = os.environ.get("WASHROOM_API_URL", "http://localhost:8001")
    params = {"is_active": "true"}
    if category:
        params["category"] = category
    url = f"{base}/v1/products?{urllib.parse.urlencode(params)}"

    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            products = json.loads(resp.read())
    except Exception as e:
        return f"error: could not reach washroom products API: {e}"

    if not products:
        return f"No products found{' in category ' + category if category else ''}."

    q_lower = query.lower().strip()
    scored = []
    for p in products:
        name = p.get("name", "").lower()
        cat = p.get("category", "").lower()
        desc = p.get("description", "").lower()
        combined = f"{name} {cat} {desc}"
        ratio = SequenceMatcher(None, q_lower, name).ratio()
        if q_lower in combined:
            ratio = max(ratio, 0.7)
        if name.startswith(q_lower) or q_lower.startswith(name):
            ratio = max(ratio, 0.8)
        q_words = q_lower.split()
        if q_words and all(w in combined for w in q_words):
            ratio = max(ratio, 0.75)
        scored.append((ratio, p))

    scored.sort(key=lambda x: x[0], reverse=True)
    matches = [(score, p) for score, p in scored if score >= 0.55]

    if not matches:
        top3 = scored[:3]
        lines = ["No close matches found. Here are some products in the catalog:"]
        for _, p in top3:
            price = p["default_price_pence"] / 100
            lines.append(f"  - {p['name']} ({p['category']}) — £{price:.2f} [id: {p['id']}]")
        return "\n".join(lines)

    lines = [f"Found {len(matches)} matching product(s):"]
    for score, p in matches[:10]:
        price = p["default_price_pence"] / 100
        sku = p.get("sku", "")
        sku_str = f", SKU: {sku}" if sku else ""
        lines.append(
            f"  - {p['name']} ({p['category']}) — £{price:.2f}{sku_str} [id: {p['id']}]"
        )
    return "\n".join(lines)
