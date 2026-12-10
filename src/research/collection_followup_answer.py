from research.tool_envelope import bounded_query_body, is_success, result_body


def build_followup_payload(
    question, answer, collection_sha256, tool_results, query_tools
):
    """The chat card payload, or None when no query tool of the scope succeeded."""
    names = set(query_tools or ())
    queries = []
    for item in tool_results or []:
        if item.get("tool") not in names or not is_success(item.get("result")):
            continue
        body = bounded_query_body(result_body(item.get("result")))
        queries.append(
            {
                "sql": (item.get("args") or {}).get("sql") or "",
                "columns": list(body.get("columns") or []),
                "rows": body["rows"],
                "row_count": body["row_count"],
                "truncated": body["truncated"],
                "source_refs": list(body.get("source_refs") or []),
            }
        )
    if not queries:
        return None
    return {
        "status": "ok",
        "kind": "knowledge_followup",
        "question": question,
        "answer": answer,
        "collection_sha256": collection_sha256,
        "queries": queries,
    }
