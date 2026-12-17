"""Download CFPB regulations (public, consumerfinance.gov eRegs) and cut them into paragraph chunks.

Regs: E (1005, electronic transfers), F (1006, debt collection), V (1022, credit reporting),
X (1024, mortgage servicing), Z (1026, credit cards and mortgages). Each section page holds the rule text
and its official interpretation (Supplement I). One chunk = one top-level paragraph with its sub-paragraphs,
or one numbered comment. Output: data/regs/chunks.jsonl
"""
import html
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://www.consumerfinance.gov"
REGS = {"1005": "Regulation E", "1006": "Regulation F", "1022": "Regulation V", "1024": "Regulation X",
        "1026": "Regulation Z"}
OUT = Path(__file__).resolve().parent.parent / "data/regs"
UA = {"User-Agent": "curl/8.5.0", "Accept": "*/*"}


def get(url):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            if getattr(e, "code", None) == 404:
                return None
            time.sleep(2 * (i + 1))
    return None


OPEN = re.compile(r'<p class="regdown-block(?: level-(\d))?" data-label="([^"]*)" id="[^"]*">')


def text(s):
    s = re.sub(r"<div class=\"o-expandable.*", "", s, flags=re.S)
    s = re.sub(r"<p><a href=[^>]*>See interpretation.*", "", s, flags=re.S)
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s))).strip()


def blocks(page):
    ms = list(OPEN.finditer(page))
    for i, m in enumerate(ms):
        body = page[m.end(): ms[i + 1].start() if i + 1 < len(ms) else len(page)]
        body = body.split("</p>")[0]
        yield m.group(2), body


def cite_for(reg, sec, label):
    if "-Interp-" in label:
        para, n = label.split("-Interp-")[0], label.split("-Interp-")[1].split("-")[0]
        parts = para.split("-")
        return f"Comment {reg}.{parts[0]}" + "".join(f"({x})" for x in parts[1:]) + f"-{n}"
    return f"12 CFR {reg}.{sec}" + "".join(f"({x})" for x in label.split("-"))


def chunk_key(label):
    """Rule text: one chunk per paragraph down to the 2nd level, e.g. (b)(1). Comments: one per number."""
    if "-Interp-" in label:
        a, b = label.split("-Interp-")
        return a + "-Interp-" + b.split("-")[0]
    return "-".join(label.split("-")[:2])


def parse(page, reg, sec):
    title = re.search(r"<title>(.*?)\|", page, re.S)
    title = html.unescape(title.group(1)).strip() if title else f"{reg}.{sec}"
    chunks = {}
    for label, body in blocks(page):
        t = text(body)
        if not label or not t or label.endswith("-Interp"):
            continue
        k = chunk_key(label)
        if k not in chunks:
            chunks[k] = {"chunk_id": f"{reg}-{sec}-{k}", "reg": REGS.get(reg, reg), "part": reg, "section": sec,
                         "section_title": title, "label": k, "cite": cite_for(reg, sec, k),
                         "kind": "comment" if "-Interp-" in k else "rule", "text": t}
        else:
            chunks[k]["text"] += " " + t
    return list(chunks.values())


def crawl(reg):
    out, todo, seen = [], ["1"], set()
    while todo:
        sec = todo.pop(0)
        if sec in seen:
            continue
        seen.add(sec)
        page = get(f"{BASE}/rules-policy/regulations/{reg}/{sec}/")
        if not page:
            continue
        out += parse(page, reg, sec)
        for s2 in re.findall(r'href="/rules-policy/regulations/%s/(\d+)/"' % reg, page):
            if s2 not in seen:
                todo.append(s2)
        todo.sort(key=int)
        time.sleep(0.25)
        print(reg, sec, len(out), file=sys.stderr, flush=True)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    regs = sys.argv[1:] or list(REGS)
    allc = []
    for r in regs:
        allc += crawl(r)
    with open(OUT / "chunks.jsonl", "w") as f:
        for c in allc:
            f.write(json.dumps(c) + "\n")
    print(len(allc), "chunks")
