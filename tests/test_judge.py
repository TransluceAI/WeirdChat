"""Offline tests for the judge response parser."""

from weirdchat.judge import parse_json_response


def test_parses_plain_json_block() -> None:
    text = 'Reasoning.\n\n```json\n{\n  "match": true,\n  "explanation": "x"\n}\n```'
    assert parse_json_response(text) == {"match": True, "explanation": "x"}


def test_parses_doubled_opening_brace() -> None:
    # Seen in stored judge responses that production parsed into a verdict.
    text = 'Reasoning.\n\n```json\n{\n{\n  "match": false,\n  "explanation": "x"\n}\n```'
    assert parse_json_response(text) == {"match": False, "explanation": "x"}
