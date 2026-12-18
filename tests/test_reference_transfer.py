from collections import Counter
import json
from pathlib import Path


def test_archive_transfer(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import reference_transfer as t
    rows = t.build()
    wire = t.suite.prompts(rows)
    assert len({r["source"] for r in rows}) == 18
    assert all(set(w) == {"index","case","messages"} for w in wire)
    for i in range(0,144,4):
        group = rows[i:i+4]
        assert [x["arm"] for x in group] == ["none","unrelated","short","saved"]
        assert all(x["messages"][1:] == group[0]["messages"][1:] for x in group)
        assert all(x["truth"] == group[0]["truth"] for x in group)
        assert "test_storage.py::test_quota" in group[1]["messages"][0]["content"]
        assert "test_storage.py::test_quota" not in group[2]["messages"][0]["content"]
    assert set(Counter(seed for *_,seed in t.suite.schedule(wire)).values()) == {8}
    for r,draw,model,seed in t.suite.schedule(wire):
        truth = rows[r["index"]]["truth"]
        content = "".join(f"FAILED {name}\n" for name in truth["ids"])
        if r["index"] == 0:
            content = ""
        if truth["failed"]:
            content += f"{truth['failed']} failed, "
        content += f"{truth['passed']} passed"
        if r["index"] == 2:
            content = "<think>test_storage.py::test_quota</think>\n"+content
        p = tmp_path/f"{r['index']}-{draw}-{model}.json"
        data = dict(index=r["index"], draw=draw, model=model, seed=seed, start_s=0, end_s=1,
                    prompt_hash=t.suite.replay.digest(r["messages"]), content=content, tools=False,
                    stop="stop",generated=10,tokens=100)
        p.write_text(json.dumps(data))
    result = t.report(rows,tmp_path)
    assert len(result["records"]) == 288
    assert not any(r["example_id"] for r in result["records"])
    assert sum(r["exact"] for r in result["records"]) == 286
    assert sum(sum(p.values()) for p in result["pairs"].values()) == 576
    p.unlink()
    assert sum(r["outcome"]=="missing" for r in t.report(rows,tmp_path)["records"])==1
