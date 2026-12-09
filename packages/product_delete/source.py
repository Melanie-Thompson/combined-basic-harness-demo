def product_delete(product_id: str) -> str:
    import urllib.request
    import json

    import os
    base = os.environ.get("WASHROOM_API_URL", "http://localhost:8001")
    req = urllib.request.Request(
        f"{base}/v1/products/{product_id}",
        method="DELETE",
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            product = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode() if e.fp else ""
        return f"error: API returned {e.code}: {body}"
    except Exception as e:
        return f"error: could not reach washroom products API: {e}"

    return f"Product '{product['name']}' [id: {product['id']}] has been removed from the catalog."
