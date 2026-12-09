def purchase_record(user_id: str, items: str, purchased_by: str, notes: str = "") -> str:
    import urllib.request
    import json

    import os
    base = os.environ.get("WASHROOM_API_URL", "http://localhost:8001")

    try:
        item_list = json.loads(items)
    except (json.JSONDecodeError, TypeError) as e:
        return f"error: could not parse items JSON: {e}"

    if not isinstance(item_list, list) or not item_list:
        return "error: items must be a non-empty JSON array of {{product_id, quantity, unit_price_pence}}"

    for i, item in enumerate(item_list):
        if "product_id" not in item:
            return f"error: item {i} missing product_id"
        if "quantity" not in item or not isinstance(item["quantity"], int) or item["quantity"] < 1:
            return f"error: item {i} has invalid quantity"

    payload = json.dumps({
        "items": item_list,
        "purchased_by": purchased_by,
        "notes": notes,
    }).encode()

    url = f"{base}/v1/service-users/{user_id}/purchases"
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "X-Actor-Id": purchased_by},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            result = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode() if e.fp else ""
        try:
            detail = json.loads(body).get("detail", body)
        except Exception:
            detail = body
        return f"error: purchase failed ({e.code}): {detail}"
    except Exception as e:
        return f"error: could not reach washroom products API: {e}"

    total = result.get("total_pence", 0)
    count = sum(i.get("quantity", 0) for i in result.get("items", []))
    purchase_id = result.get("id", "?")
    return (
        f"Purchase recorded successfully.\n"
        f"  ID: {purchase_id}\n"
        f"  Items: {count} product(s)\n"
        f"  Total: £{total / 100:.2f}\n"
        f"  Purchased by: {purchased_by}"
    )
