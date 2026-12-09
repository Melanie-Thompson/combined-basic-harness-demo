def image_classify(visual_description: str) -> str:
    import urllib.request
    import json
    from difflib import SequenceMatcher

    desc = visual_description.lower().strip()
    if not desc:
        return json.dumps({"category": "irrelevant", "workflow": None, "dag": None})

    receipt_signals = [
        "receipt", "till", "checkout", "total", "subtotal", "paid",
        "change", "vat", "tax", "transaction", "barcode", "price list",
        "itemised", "itemized", "line items", "qty", "quantity",
        "purchase", "bought", "cost", "£", "pence", "gbp",
    ]
    product_signals = [
        "bottle", "tube", "packet", "box", "container", "pump",
        "shampoo", "conditioner", "soap", "hand wash", "body wash",
        "toothpaste", "toothbrush", "deodorant", "razor", "cream",
        "lotion", "tissue", "wipes", "towel", "flannel", "comb",
        "nail", "cotton", "sanitiser", "sanitizer", "gel",
        "label", "brand", "product", "packaging",
    ]

    def _score(signals):
        hits = sum(1 for s in signals if s in desc)
        fuzzy = sum(
            1 for s in signals
            if any(SequenceMatcher(None, s, word).ratio() > 0.8 for word in desc.split())
        )
        return hits + fuzzy * 0.5

    receipt_score = _score(receipt_signals)
    product_score = _score(product_signals)

    if receipt_score >= 2 and receipt_score > product_score:
        category = "receipt"
    elif product_score >= 2 and product_score > receipt_score:
        category = "product_photo"
    elif receipt_score >= 1 or product_score >= 1:
        category = "receipt" if receipt_score >= product_score else "product_photo"
    else:
        return json.dumps({
            "category": "irrelevant",
            "workflow": None,
            "dag": None,
        })

    # Fetch the ingestion workflow DAG from the washroom API
    try:
        import os
        _api = os.environ.get("WASHROOM_API_URL", "http://localhost:8001")
        url = f"{_api}/v1/workflows/receipt_ingestion"
        with urllib.request.urlopen(url, timeout=5) as resp:
            workflow = json.loads(resp.read())
    except Exception:
        workflow = None

    return json.dumps({
        "category": category,
        "confidence": "high" if max(receipt_score, product_score) >= 4 else "medium" if max(receipt_score, product_score) >= 2 else "low",
        "workflow": "receipt_ingestion",
        "dag": workflow,
    })
