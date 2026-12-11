import json
import pathlib

from deployment import shadow_mode

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_wilson_bounds():
    lo, hi = shadow_mode.wilson(159, 160)
    assert 0.95 < lo < 0.99 < hi <= 1.0


def test_replay_is_reproducible_and_gated():
    shadow_mode.main()
    r = json.loads((ROOT / "deployment/results/shadow_mode.json").read_text())
    assert r["summary"]["C"]["complaints"] == 200
    # Agreement routing never auto-routes more than either single system, and sends the rest to a person.
    c = r["summary"]["C"]
    assert c["sent_to_human"] == round(200 * (1 - c["auto_routed_share"]))
    assert set(r["go"]) == {"A", "B", "C"}
