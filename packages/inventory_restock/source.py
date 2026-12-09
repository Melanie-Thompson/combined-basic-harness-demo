def inventory_restock(user_id: str, items: str, restocked_by: str) -> str:
    import urllib.request
    import json

    import os
    base = os.environ.get("WASHROOM_API_URL", "http://localhost:8001")

    try:
        item_list = json.loads(items)
    except (json.JSONDecodeError, TypeError) as e:
        return f"error: could not parse items JSON: {e}"

    if not isinstance(item_list, list) or not item_list:
        return "error: items must be a non-empty JSON array of {{product_id, quantity}}"

    payload = json.dumps({
        "items": item_list,
        "restocked_by": restocked_by,
    }).encode()

    url = f"{base}/v1/service-users/{user_id}/inventory/restock"
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "X-Actor-Id": restocked_by},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            results = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode() if e.fp else ""
        return f"error: restock failed ({e.code}): {body[:200]}"
    except Exception as e:
        return f"error: could not reach washroom products API: {e}"

    lines = [f"Inventory updated for user {user_id}:"]
    for item in results:
        lines.append(f"  - product {item['product_id']}: new quantity {item['new_quantity']}")
    return "\n".join(lines)
