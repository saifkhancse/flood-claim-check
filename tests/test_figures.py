from floodcheck import figures


def test_verdict_shares_add_up_per_model_and_condition():
    rows = [{"draft_model": "m", "condition": "c0", "verdict": v}
            for v in ("supported", "supported", "contradicted", "unverifiable")]
    rows.append({"draft_model": "m", "condition": "c2", "verdict": "supported"})
    s = figures.verdict_shares(rows)
    assert s["m", "c0"] == {"supported": 0.5, "contradicted": 0.25, "unverifiable": 0.25}
    assert s["m", "c2"]["contradicted"] == 0
