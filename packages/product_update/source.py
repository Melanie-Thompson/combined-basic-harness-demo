def product_update(product_id: str, name: str = "", category: str = "", price_pence: int = -1, description: str = "", is_active: bool = True) -> str:
    import urllib.request
    import json

    import os
    base = os.environ.get("WASHROOM_API_URL", "http://localhost:8001")
    payload: dict = {}
    if name:
        payload["name"] = name
    if category:
        payload["category"] = category
    if price_pence >= 0:
        payload["default_price_pence"] = price_pence
    if description:
        payload["description"] = description
    if not is_active:
        payload["is_active"] = False

    if not payload:
        return "error: no fields to update — provide at least one of: name, category, price_pence, description, is_active"

    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{base}/v1/products/{product_id}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="PUT",
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            product = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode() if e.fp else ""
        return f"error: API returned {e.code}: {body}"
    except Exception as e:
        return f"error: could not reach washroom products API: {e}"

    price = product["default_price_pence"] / 100
    return (
        f"Product updated successfully:\n"
        f"  - {product['name']} ({product['category']}) — £{price:.2f} [id: {product['id']}]"
    )
