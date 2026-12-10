from tools.value_references import ValueReferenceError

EVIDENCE_FIELDS = (
    "source_id",
    "url",
    "published_date",
    "search_receipt",
    "matched_query_ids",
    "discovery_receipt",
)
QUOTE_FIELDS = ("start", "end", "quote", "quote_receipt")


def discovery_rows(body, path):
    rows = []
    try:
        for index, row in enumerate(body["candidates"]):
            evidence = {
                "request_id": body["request_id"],
                **{field: row[field] for field in EVIDENCE_FIELDS},
            }
            rows.append(
                (
                    evidence,
                    {
                        "kind": "discovery_evidence",
                        "field": "discovery_evidence",
                        "path": f"{path}.candidates[{index}].discovery_evidence",
                        "request_id": body["request_id"],
                        "source_id": row["source_id"],
                    },
                )
            )
    except (KeyError, TypeError):
        raise ValueReferenceError(
            "invalid_discovery_result", f"{path}.candidates"
        ) from None
    return rows


def _same(quote, row):
    return isinstance(quote, dict) and all(
        quote.get(field) == row[field] for field in QUOTE_FIELDS
    )


def signed_card_quotes(bodies, source_id, quotes):
    """Returns each quote as the signed row it matches, extra keys dropped.
    Raises unknown_reference for a quote that no sign result of this source
    contains."""
    signed = [
        {field: row[field] for field in QUOTE_FIELDS}
        for body in bodies
        if body.get("source_id") == source_id
        for row in body.get("quotes") or []
        if isinstance(row, dict) and all(field in row for field in QUOTE_FIELDS)
    ]
    verified = []
    for index, quote in enumerate(quotes):
        match = next((row for row in signed if _same(quote, row)), None)
        if match is None:
            raise ValueReferenceError(
                "unknown_reference",
                f"$.quotes[{index}]",
                "Copy start, end, quote and quote_receipt unchanged from a"
                " sign_snapshot_quotes result for this source.",
            )
        verified.append(dict(match))
    return verified
