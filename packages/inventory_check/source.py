def inventory_check(user_id: str = "", check_missing: bool = False) -> str:
    import urllib.request
    import urllib.parse
    import json

    import os
    base = os.environ.get("WASHROOM_API_URL", "http://localhost:8001")

    if check_missing:
        params = {}
        if user_id:
            params["user_id"] = user_id
        url = f"{base}/v1/inventory/missing"
        if params:
            url += f"?{urllib.parse.urlencode(params)}"
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                missing = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode() if e.fp else ""
            return f"error: missing products check failed ({e.code}): {body[:200]}"
        except Exception as e:
            return f"error: could not reach washroom products API: {e}"

        if not missing:
            scope = f"user {user_id}" if user_id else "all users"
            return f"No missing or low-stock products found for {scope}."

        lines = [f"Products below minimum stock ({len(missing)} found):"]
        for item in missing:
            lines.append(
                f"  - {item.get('product_name', '?')} — "
                f"current: {item.get('quantity', 0)}, "
                f"minimum: {item.get('min_stock_threshold', '?')}"
                + (f" (user: {item.get('user_id', '?')})" if not user_id else "")
            )
        return "\n".join(lines)

    if not user_id:
        return "error: user_id is required when check_missing is false"

    url = f"{base}/v1/service-users/{user_id}/inventory"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            inventory = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode() if e.fp else ""
        return f"error: inventory check failed ({e.code}): {body[:200]}"
    except Exception as e:
        return f"error: could not reach washroom products API: {e}"

    if not inventory:
        return f"No inventory records found for user {user_id}."

    lines = [f"Inventory for user {user_id} ({len(inventory)} product(s)):"]
    for item in inventory:
        last_restock = item.get("last_restocked_at", "never")
        lines.append(
            f"  - {item.get('product_name', item.get('product_id', '?'))} — "
            f"qty: {item.get('quantity', 0)}, "
            f"last restocked: {last_restock}"
        )
    return "\n".join(lines)
