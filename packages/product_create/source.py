def product_create(name: str, category: str, price_pence: int, description: str = "") -> str:
    import urllib.request
    import json

    import os
    base = os.environ.get("WASHROOM_API_URL", "http://localhost:8001")
    payload = json.dumps({
        "name": name,
        "category": category,
        "default_price_pence": price_pence,
        "description": description,
    }).encode()

    req = urllib.request.Request(
        f"{base}/v1/products",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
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
        f"Product created successfully:\n"
        f"  - {product['name']} ({product['category']}) — £{price:.2f} [id: {product['id']}]"
    )
