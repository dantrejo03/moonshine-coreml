#!/usr/bin/env python3
"""
Turns an Xcode Instruments Allocations/Leaks .trace into files an LLM can read.

Instruments' own tables (Allocations > Statistics, Allocations List, VM Tracker > Regions Map) are exported with
`xctrace export`. Run from the top of the repo, on a Mac with Xcode 13 or later:

    python3 scripts/export_instruments_trace.py internal/traces/stage8_memory_cache_pipeline.trace
    python3 scripts/export_instruments_trace.py MyApp.trace -o MyApp_llm --top 50 --calltree calltree.txt

What you get (in MyApp_llm/, next to the trace, unless you pass -o):

    README_FOR_LLM.md  Start here. What was recorded, what each file holds, and
                       summaries worked out from every row: the biggest categories,
                       responsible callers and libraries, and leaks. Small enough
                       to give to an LLM whole.
    *.csv              One CSV per Instruments table with every row. These can be
                       large: have the LLM filter them with a script, not read them.
    calltree.txt       Only with --calltree: a call tree you copied out of Instruments
                       (Call Tree view > Edit > Deep Copy) and saved to a text file.

Uses only the Python standard library, so the python3 that comes with Xcode works.
Set the XCTRACE environment variable to use a specific xctrace binary
(default: "xcrun xctrace").
"""

import argparse
import csv
import datetime
import heapq
import io
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter


# --------------------------------------------------------------------------- xctrace

def xctrace_base():
    custom = os.environ.get("XCTRACE")
    return shlex.split(custom) if custom else ["xcrun", "xctrace"]


def run_xctrace(args):
    cmd = xctrace_base() + args
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        sys.exit("Couldn't run '%s'. This script needs a Mac with Xcode 13 or later "
                 "(check with: xcrun xctrace version)." % cmd[0])
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).decode("utf-8", "replace").strip()
        raise RuntimeError(msg or "xctrace exited with status %d" % proc.returncode)
    return proc.stdout


def xpath_literal(s):
    if '"' not in s:
        return '"%s"' % s
    if "'" not in s:
        return "'%s'" % s
    return None


def detail_xpath(run_no, track, t_index, detail, d_index):
    t = xpath_literal(track)
    d = xpath_literal(detail)
    t_sel = "[@name=%s]" % t if t else "[%d]" % t_index
    d_sel = "[@name=%s]" % d if d else "[%d]" % d_index
    return '/trace-toc/run[@number="%s"]/tracks/track%s/details/detail%s' % (run_no, t_sel, d_sel)


def parse_toc(xml_bytes):
    root = ET.fromstring(xml_bytes)
    runs = []
    for run in root.iter("run"):
        info = []
        target = run.find("info/target")
        if target is not None:
            proc = target.find("process")
            if proc is not None and proc.get("name"):
                info.append(("Process", "%s (pid %s)" % (proc.get("name"), proc.get("pid", "?"))))
            dev = target.find("device")
            if dev is not None:
                bits = [dev.get(k) for k in ("model", "platform", "os-version") if dev.get(k)]
                if bits:
                    info.append(("Device", ", ".join(bits)))
        summary = run.find("info/summary")
        if summary is not None:
            for child in summary:
                text = (child.text or "").strip()
                if text and len(child) == 0:
                    info.append((child.tag.replace("-", " ").capitalize(), text))
        tracks = []
        for ti, track in enumerate(run.findall("tracks/track"), 1):
            name = track.get("name")
            details = [(di, d.get("name")) for di, d in enumerate(track.findall("details/detail"), 1)
                       if d.get("name") and d.get("kind", "table") == "table"]
            if name and details:
                tracks.append((ti, name, details))
        tables = sorted({t.get("schema") for t in run.findall("data/table") if t.get("schema")})
        runs.append({"number": run.get("number", str(len(runs) + 1)),
                     "info": info, "tracks": tracks, "tables": tables})
    return runs


# --------------------------------------------------------------------------- XML rows

NUMERIC_TAG_HINTS = ("size", "bytes", "count", "time", "duration", "weight", "int", "decimal", "address")


def resolve(el, ids):
    """Value of one cell. Handles xctrace's id/ref de-duplication and backtraces."""
    ref = el.get("ref")
    if ref is not None:
        return ids.get(ref, "")
    tag = el.tag
    text = (el.text or "").strip()
    fmt = el.get("fmt")
    kid_vals = [resolve(k, ids) for k in el]  # also registers ids of nested elements
    if tag == "sentinel":
        val = ""
    elif tag == "frame":
        val = el.get("name") or el.get("addr") or ""
    elif tag == "binary":
        val = el.get("name") or ""
    elif ("backtrace" in tag or "stack" in tag) and kid_vals:
        val = " <- ".join(v for v in kid_vals if v)
    elif text and (fmt is None or any(h in tag for h in NUMERIC_TAG_HINTS)):
        val = text
    elif fmt is not None:
        val = fmt
    elif kid_vals:
        val = "; ".join(v for v in kid_vals if v)
    else:
        val = text
    if el.get("id") is not None:
        ids[el.get("id")] = val
    return val


# xctrace writes some attribute names that aren't valid XML, such as VM Tracker's `resident-%`, which makes the
# whole export unreadable to an XML parser. They are renamed before parsing.
INVALID_ATTRIBUTE_NAME = re.compile(r'(\s[A-Za-z_][\w.-]*)%=')


def make_attribute_names_valid(xml_path):
    """Rewrites xml_path in place, renaming attributes like `resident-%` to `resident-percent`."""
    valid_path = xml_path + ".valid"
    with open(xml_path, encoding="utf-8", errors="replace") as source, \
            open(valid_path, "w", encoding="utf-8") as destination:
        for line in source:
            destination.write(INVALID_ATTRIBUTE_NAME.sub(r'\1percent=', line))
    os.replace(valid_path, xml_path)


def iter_rows(xml_path, with_values=True):
    """Stream <row> elements from an xctrace export as dicts, without loading the whole file."""
    ids = {}
    schema = None
    parents = []
    for event, elem in ET.iterparse(xml_path, events=("start", "end")):
        if event == "start":
            parents.append(elem)
            continue
        parents.pop()
        if elem.tag == "schema":
            schema = [(c.findtext("mnemonic") or c.findtext("name") or "").strip() or "col%d" % i
                      for i, c in enumerate(elem.findall("col"))]
        elif elem.tag == "row":
            row = dict(elem.attrib)
            kids = list(elem)
            if kids:
                positional = schema is not None and len(schema) == len(kids)
                for i, kid in enumerate(kids):
                    name = schema[i] if positional else kid.tag
                    while name in row:
                        name += "_"
                    row[name] = resolve(kid, ids) if with_values else None
            yield row
            if parents:
                parents[-1].remove(elem)


# --------------------------------------------------------------------------- helpers

_UNITS = {"": 1, "b": 1, "byte": 1, "bytes": 1,
          "k": 1024, "kb": 1024, "kib": 1024,
          "m": 1024 ** 2, "mb": 1024 ** 2, "mib": 1024 ** 2,
          "g": 1024 ** 3, "gb": 1024 ** 3, "gib": 1024 ** 3,
          "t": 1024 ** 4, "tb": 1024 ** 4, "tib": 1024 ** 4}
_NUM = re.compile(r"^\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)\s*([A-Za-z]*)\s*$")


def to_number(v):
    if v is None:
        return None
    m = _NUM.match(str(v))
    if not m or m.group(2).lower() not in _UNITS:
        return None
    return float(m.group(1).replace(",", "")) * _UNITS[m.group(2).lower()]


def human_bytes(n):
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return "%d B" % n if unit == "B" else "%.1f %s" % (n, unit)
        n /= 1024.0


def human_count(n):
    return "{:,}".format(int(n))


def pct(part, whole):
    return "%.1f%%" % (100.0 * part / whole) if whole else "-"


def find_col(cols, patterns, exclude=()):
    for pat in patterns:
        for c in cols:
            lc = c.lower()
            if re.search(pat, lc) and not any(re.search(x, lc) for x in exclude):
                return c
    return None


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "table"


def md_cell(v, maxlen=110):
    s = "" if v is None else str(v)
    s = s.replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return s if len(s) <= maxlen else s[:maxlen - 1] + "…"


def md_table(headers, rows):
    out = ["| " + " | ".join(md_cell(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(md_cell(v) for v in r) + " |")
    return "\n".join(out)


def csv_snippet(cols, rows, maxlen=150):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        vals = []
        for c in cols:
            s = "" if r.get(c) is None else str(r.get(c))
            vals.append(s if len(s) <= maxlen else s[:maxlen - 1] + "…")
        w.writerow(vals)
    return buf.getvalue().rstrip("\n")


LIVE_TRUE = {"yes", "true", "1", "•", "✓", "✔", "live", "persistent", "y"}


class Group(object):
    __slots__ = ("n", "bytes", "pn", "pbytes")

    def __init__(self):
        self.n = 0
        self.bytes = 0.0
        self.pn = 0
        self.pbytes = 0.0


# --------------------------------------------------------------------------- one table

def process_table(xml_path, csv_path, title, top):
    # Pass 1: find every column name (rows may leave out empty attributes).
    cols, seen, nrows = [], set(), 0
    for row in iter_rows(xml_path, with_values=False):
        nrows += 1
        for k in row:
            if k not in seen:
                seen.add(k)
                cols.append(k)

    res = {"title": title, "rows": nrows, "cols": cols, "csv": None, "csv_bytes": 0,
           "sections": [], "notes": [], "sample": [], "glance": None}
    if nrows == 0:
        res["notes"].append("This table is empty in the trace.")
        return res

    size_c = find_col(cols, [r"^size$", r"^size-in-bytes$", r"^bytes$", r"size"],
                      exclude=[r"persistent", r"transient", r"total"])
    caller_c = find_col(cols, [r"responsible.*(caller|frame|symbol)", r"^(caller|frame|symbol)$"],
                        exclude=[r"librar"])
    lib_c = find_col(cols, [r"responsible.*librar", r"librar", r"^binary$"])
    cat_c = find_col(cols, [r"^category$", r"leaked-object", r"category", r"^(object|type|class)"])
    live_c = find_col(cols, [r"^live$", r"is-live", r"^persistent$", r"(^|[^a-z])live([^a-z]|$)"])
    count_c = find_col(cols, [r"^count$"])
    bt_c = find_col(cols, [r"backtrace", r"stack"])
    is_stats = "statistic" in title.lower() or (
        size_c is None and find_col(cols, [r"persistent"]) is not None)

    # Statistics-style table: rank rows by a couple of columns.
    rank_cols = []
    if is_stats:
        pb = find_col(cols, [r"persistent.*bytes", r"bytes.*persistent"], exclude=[r"transient"])
        tc = find_col(cols, [r"(count|#|num).*transient", r"transient.*(count|#|num)", r"^transient$"],
                      exclude=[r"bytes"])
        tb = find_col(cols, [r"total.*bytes", r"bytes.*total"], exclude=[r"transient", r"persistent"])
        for c in (pb, tc or tb):
            if c and c not in rank_cols:
                rank_cols.append(c)
        if not rank_cols:
            any_bytes = find_col(cols, [r"bytes"])
            if any_bytes:
                rank_cols.append(any_bytes)
    heaps = dict((c, []) for c in rank_cols)

    # List-style table: group rows by who/what allocated them.
    dims = []
    if not is_stats and (size_c or count_c or live_c):
        if caller_c:
            label = "Responsible caller" + (" [library]" if lib_c else "")
            if lib_c:
                dims.append((label, lambda r: "%s  [%s]" % (r.get(caller_c) or "(none)", r.get(lib_c) or "?")))
            else:
                dims.append((label, lambda r: r.get(caller_c) or "(none)"))
        if lib_c:
            dims.append(("Responsible library", lambda r: r.get(lib_c) or "(none)"))
        if cat_c:
            dims.append(("Category" if "categ" in cat_c.lower() else cat_c,
                         lambda r: r.get(cat_c) or "(none)"))
        if bt_c:
            dims.append(("Backtrace (first 8 frames)",
                         lambda r: " <- ".join((r.get(bt_c) or "(none)").split(" <- ")[:8])))
    groups = [dict() for _ in dims]
    total = Group()
    live_vals = Counter()

    # Pass 2: write the CSV and aggregate.
    seq = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row in iter_rows(xml_path):
            w.writerow([row.get(c, "") for c in cols])
            if len(res["sample"]) < 5:
                res["sample"].append(row)
            seq += 1
            for c, h in heaps.items():
                v = to_number(row.get(c))
                if v is None:
                    continue
                item = (v, -seq, row)
                if len(h) < top:
                    heapq.heappush(h, item)
                elif item > h[0]:
                    heapq.heapreplace(h, item)
            if dims or size_c or count_c:
                size = to_number(row.get(size_c)) if size_c else None
                size = size or 0.0
                cnt = to_number(row.get(count_c)) if count_c else None
                cnt = int(cnt) if cnt is not None else 1
                live = False
                if live_c:
                    lv = (row.get(live_c) or "").strip().lower()
                    if len(live_vals) < 50 or lv in live_vals:
                        live_vals[lv] += 1
                    live = lv in LIVE_TRUE
                for g in [total] + [gd.setdefault(fn(row), Group()) for (_, fn), gd in zip(dims, groups)]:
                    g.n += cnt
                    g.bytes += size
                    if live:
                        g.pn += cnt
                        g.pbytes += size
    res["csv"] = os.path.basename(csv_path)
    res["csv_bytes"] = os.path.getsize(csv_path)

    # Statistics output.
    if is_stats:
        shown = [c for c in cols if c.lower() != "graph"]
        for c in rank_cols:
            ranked = sorted(heaps[c], reverse=True)
            res["sections"].append((
                "Top %d rows by `%s`" % (len(ranked), c),
                md_table(shown, [[r.get(x, "") for x in shown] for _, _, r in ranked])))
        if rank_cols:
            res["notes"].append("Rows named like `All Heap & Anonymous VM`, `All Heap Allocations` "
                                "or `All Anonymous VM` are Instruments' own totals, not single types.")
        else:
            res["notes"].append("Couldn't tell which column holds bytes, so no ranking; "
                                "see the sample rows and the CSV.")

    # Grouped output.
    if dims or size_c or count_c:
        live_ok = bool(live_c) and any(v in LIVE_TRUE for v in live_vals)
        if live_c:
            seen_vals = ", ".join("`%s` (%s rows)" % (v or "(empty)", human_count(n))
                                  for v, n in live_vals.most_common(6))
            if live_ok:
                res["notes"].append("Persistent = rows whose `%s` column is one of: %s. Values seen: %s."
                                    % (live_c, ", ".join(sorted(v for v in live_vals if v in LIVE_TRUE)),
                                       seen_vals))
            else:
                res["notes"].append("Column `%s` looks like a live/persistent flag, but none of its values "
                                    "(%s) were recognised as 'live', so persistent figures are left out."
                                    % (live_c, seen_vals))
        has_bytes = size_c is not None
        noun = "leaked objects" if "leak" in title.lower() else "allocations"
        if has_bytes:
            glance = "%s %s, %s total" % (human_count(total.n), noun, human_bytes(total.bytes))
            if live_ok:
                glance += "; %s persistent in %s allocations" % (human_bytes(total.pbytes), human_count(total.pn))
        else:
            glance = "%s rows" % human_count(total.n)
        res["glance"] = glance
        res["notes"].insert(0, "Totals: " + glance + ".")
        if count_c:
            res["notes"].append("Counts use the `%s` column." % count_c)

        for (label, _), gd in zip(dims, groups):
            if live_ok and has_bytes:
                key = lambda kv: (kv[1].pbytes, kv[1].bytes)
                heads = [label, "Persistent", "% of persistent", "# persistent", "Total allocated", "# total"]
                rowf = lambda k, g: [k, human_bytes(g.pbytes), pct(g.pbytes, total.pbytes),
                                     human_count(g.pn), human_bytes(g.bytes), human_count(g.n)]
                what = "persistent bytes"
            elif has_bytes:
                key = lambda kv: (kv[1].bytes, kv[1].n)
                heads = [label, "Bytes", "% of bytes", "Count"]
                rowf = lambda k, g: [k, human_bytes(g.bytes), pct(g.bytes, total.bytes), human_count(g.n)]
                what = "bytes"
            else:
                key = lambda kv: kv[1].n
                heads = [label, "Count", "% of rows"]
                rowf = lambda k, g: [k, human_count(g.n), pct(g.n, total.n)]
                what = "count"
            ranked = heapq.nlargest(top, gd.items(), key=key)
            res["sections"].append((
                "Top %d by %s, grouped by %s (%s distinct)" % (len(ranked), what, label.lower(),
                                                              human_count(len(gd))),
                md_table(heads, [rowf(k, g) for k, g in ranked])))
            if live_ok and has_bytes and total.n > total.pn:
                churn = heapq.nlargest(min(top, 15), gd.items(), key=lambda kv: kv[1].n - kv[1].pn)
                churn = [(k, g) for k, g in churn if g.n - g.pn > 0]
                if churn:
                    res["sections"].append((
                        "Most transient (allocated then freed) by %s" % label.lower(),
                        md_table([label, "# transient", "Transient bytes", "# total"],
                                 [[k, human_count(g.n - g.pn), human_bytes(g.bytes - g.pbytes),
                                   human_count(g.n)] for k, g in churn])))
    return res


# --------------------------------------------------------------------------- README

def write_readme(path, trace, runs, results, calltree, calltree_lines, errors, top):
    L = []
    L.append("# Memory allocation data from `%s`" % os.path.basename(trace))
    L.append("")
    L.append("Exported %s by scripts/export_instruments_trace.py from an Xcode Instruments trace."
             % datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
    L.append("")
    L.append("## How to read this folder")
    L.append("")
    L.append("- **Start with this file.** The summaries below were computed from every row in the CSVs, "
             "so they're complete, not samples. Tables show the top %d entries." % top)
    L.append("- **The CSV files hold every row** and can be very large. Don't read them whole: filter or "
             "aggregate them with a script, using the column names listed under each table.")
    L.append("- **Persistent** = still allocated when recording stopped (where growth and leaks show up). "
             "**Transient** = allocated and freed during the recording (churn).")
    L.append("- **Responsible caller / library** = the frame and binary Instruments credits with the "
             "allocation. **Category** = the type or allocation kind (a class name, `Malloc 64 Bytes`, "
             "`VM: ...`).")
    L.append("- Sizes use 1 KiB = 1024 bytes.")
    L.append("")

    for run in runs:
        multi = len(runs) > 1
        L.append("## Recording" + (" (run %s)" % run["number"] if multi else ""))
        L.append("")
        for k, v in run["info"]:
            L.append("- %s: %s" % (k, v))
        if not run["info"]:
            L.append("- (no recording details in the trace)")
        L.append("")

    glance = [(r["title"], r["glance"]) for r in results if r["glance"]]
    if glance:
        L.append("## At a glance")
        L.append("")
        for t, g in glance:
            L.append("- **%s:** %s" % (t, g))
        L.append("")

    L.append("## Files")
    L.append("")
    rows = []
    for r in results:
        if r["csv"]:
            rows.append(["`%s`" % r["csv"], human_count(r["rows"]), human_bytes(r["csv_bytes"]),
                         "Every row of %s" % r["title"]])
    if calltree:
        rows.append(["`calltree.txt`", human_count(calltree_lines), human_bytes(os.path.getsize(calltree)),
                     "Call tree copied from Instruments (Deep Copy), tab-indented"])
    L.append(md_table(["File", "Rows", "Size", "Contents"], rows) if rows else "(no files with data)")
    L.append("")

    for r in results:
        L.append("## %s" % r["title"])
        L.append("")
        if r["csv"]:
            L.append("File `%s`, %s rows. Columns: %s"
                     % (r["csv"], human_count(r["rows"]), ", ".join("`%s`" % c for c in r["cols"])))
            L.append("")
        for n in r["notes"]:
            L.append("- " + n)
        if r["notes"]:
            L.append("")
        for heading, body in r["sections"]:
            L.append("### " + heading)
            L.append("")
            L.append(body)
            L.append("")
        if r["sample"]:
            L.append("### First %d rows, as in the CSV" % len(r["sample"]))
            L.append("")
            L.append("```csv")
            L.append(csv_snippet(r["cols"], r["sample"]))
            L.append("```")
            L.append("")

    if calltree:
        L.append("## Call tree (`calltree.txt`)")
        L.append("")
        if calltree_lines > 80:
            L.append("Copied from Instruments' Call Tree view. The first 80 of %s lines are below; "
                     "search the file for the rest." % human_count(calltree_lines))
        else:
            L.append("Copied from Instruments' Call Tree view. Full contents:")
        L.append("")
        L.append("```")
        with open(calltree, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i >= 80:
                    break
                L.append(line.rstrip("\n"))
        L.append("```")
        L.append("")

    if errors:
        L.append("## Tables that couldn't be exported")
        L.append("")
        for t, e in errors:
            L.append("- %s: %s" % (t, e.splitlines()[0] if e else "unknown error"))
        L.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(
        description="Export an Instruments Allocations/Leaks .trace to CSVs plus a summary an LLM can read.")
    ap.add_argument("trace", help="path to the .trace package")
    ap.add_argument("-o", "--out", help="output folder (default: <trace name>_llm next to the trace)")
    ap.add_argument("--top", type=int, default=40, help="rows per summary table (default 40)")
    ap.add_argument("--calltree", help="text file with a call tree copied from Instruments (Edit > Deep Copy)")
    ap.add_argument("--tracks", help="only these tracks, comma-separated (default: all, e.g. Allocations,Leaks)")
    ap.add_argument("--keep-xml", action="store_true", help="also keep xctrace's raw XML in <out>/raw_xml")
    args = ap.parse_args()

    trace = os.path.abspath(os.path.normpath(os.path.expanduser(args.trace)))
    if not os.path.exists(trace):
        sys.exit("No such trace: %s" % trace)
    if args.calltree and not os.path.isfile(args.calltree):
        sys.exit("No such call tree file: %s" % args.calltree)
    base = re.sub(r"\.trace$", "", os.path.basename(trace))
    out = os.path.abspath(args.out or os.path.join(os.path.dirname(trace), base + "_llm"))
    os.makedirs(out, exist_ok=True)
    wanted = set(t.strip().lower() for t in args.tracks.split(",")) if args.tracks else None

    print("Reading table of contents of %s ..." % trace, file=sys.stderr)
    try:
        toc = run_xctrace(["export", "--input", trace, "--toc"])
    except RuntimeError as e:
        sys.exit("xctrace couldn't read the trace:\n%s" % e)
    runs = parse_toc(toc)

    if args.keep_xml:
        xml_dir = os.path.join(out, "raw_xml")
        os.makedirs(xml_dir, exist_ok=True)
        with open(os.path.join(xml_dir, "toc.xml"), "wb") as f:
            f.write(toc)
    else:
        xml_dir = tempfile.mkdtemp(prefix="trace_to_llm_")

    results, errors = [], []
    try:
        for run in runs:
            prefix = "run%s__" % run["number"] if len(runs) > 1 else ""
            for ti, track, details in run["tracks"]:
                if wanted and track.lower() not in wanted:
                    continue
                for di, detail in details:
                    title = "%s › %s" % (track, detail)
                    if len(runs) > 1:
                        title = "Run %s: %s" % (run["number"], title)
                    name = prefix + slug(track) + "__" + slug(detail)
                    xml_path = os.path.join(xml_dir, name + ".xml")
                    if os.path.exists(xml_path):
                        os.remove(xml_path)
                    t0 = time.time()
                    print("Exporting %s ..." % title, file=sys.stderr)
                    try:
                        run_xctrace(["export", "--input", trace,
                                     "--xpath", detail_xpath(run["number"], track, ti, detail, di),
                                     "--output", xml_path])
                        if not os.path.exists(xml_path):
                            raise RuntimeError("xctrace reported success but wrote no file")
                    except RuntimeError as e:
                        print("  failed: %s" % str(e).splitlines()[0], file=sys.stderr)
                        errors.append((title, str(e)))
                        continue
                    csv_path = os.path.join(out, name + ".csv")
                    make_attribute_names_valid(xml_path)
                    try:
                        r = process_table(xml_path, csv_path, title, args.top)
                    except ET.ParseError as e:
                        if os.path.exists(csv_path):
                            os.remove(csv_path)
                        print("  couldn't parse the export: %s" % e, file=sys.stderr)
                        errors.append((title, "couldn't parse xctrace's XML: %s" % e))
                        continue
                    results.append(r)
                    print("  %s rows in %.1fs" % (human_count(r["rows"]), time.time() - t0), file=sys.stderr)
    finally:
        if not args.keep_xml:
            shutil.rmtree(xml_dir, ignore_errors=True)

    calltree, calltree_lines = None, 0
    if args.calltree:
        calltree = os.path.join(out, "calltree.txt")
        if os.path.abspath(args.calltree) != calltree:
            shutil.copyfile(args.calltree, calltree)
        with open(calltree, encoding="utf-8", errors="replace") as f:
            calltree_lines = sum(1 for _ in f)

    if not results and not errors:
        tables = sorted({t for r in runs for t in r["tables"]})
        sys.exit("Found no Allocations, Leaks or other track tables to export in this trace.\n"
                 "Raw tables present: %s\n"
                 "Exporting Allocations data needs Xcode 13 or later; check with: xcrun xctrace version"
                 % (", ".join(tables) or "none"))

    readme = os.path.join(out, "README_FOR_LLM.md")
    write_readme(readme, trace, runs, results, calltree, calltree_lines, errors, args.top)
    print("\nDone. Give your LLM this folder and tell it to start with README_FOR_LLM.md:\n  %s" % out,
          file=sys.stderr)
    if errors:
        print("%d table(s) couldn't be exported; they're listed at the end of the README." % len(errors),
              file=sys.stderr)


if __name__ == "__main__":
    main()
