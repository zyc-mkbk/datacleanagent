"""Local, rule-based K29 discharge-note pilot. Never pass note text to an Agent or service."""

import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from lib.terminology.k29 import LABS, NOTES, PINS
from lib.terminology.runtime import digest, save

ROOT = Path(__file__).resolve().parent
PANEL = ROOT / "notes_terms.csv"
CATALOG = ROOT / ".local" / "notes_catalog"

# Use only a few unambiguous variants, no acronyms, numeric thresholds or disease inference.
VARIANTS = {
    "Fever": ["fevers", "pyrexia"],
    "Hyperglycemia": ["high blood glucose", "high blood sugar"],
    "Hypoglycemia": ["low blood sugar", "hypoglycaemia"],
    "Anemia": ["anaemia"], "Diarrhea": ["diarrhoea"],
    "Headache": ["headaches"], "Seizure": ["seizures"],
    "Dyspnea": ["shortness of breath", "difficulty breathing", "dyspnoea"],
    "Hematemesis": ["vomiting blood"], "Dysphagia": ["difficulty swallowing"],
    "Hematuria": ["blood in urine"],
}
SECTIONS = {
    "family_history": r"family (?:medical )?(?:history|hx)|fhx?",
    "history": r"past (?:medical(?: and surgical)?|surgical) (?:history|hx)|pmhx?|pshx?",
    "instruction": r"discharge instructions?|follow[- ]?up (?:instructions?|plans?|appointments?)|"
                   r"discharge disposition|patient instructions?|discharge recommendations?",
    "medication": r"(?:discharge |home |admission )?(?:medications?|meds)(?: (?:on|at) (?:admission|discharge))?",
    "other": r"allergies|social history|service|(?:major )?surgical or invasive procedure|pertinent results|"
             r"discharge condition|condition at discharge|procedures?|laboratory data",
    "diagnosis": r"(?:primary |secondary )?discharge diagnos(?:is|es)|final diagnos(?:is|es)",
    "complaint": r"chief complaint|presenting complaint",
    "current": r"history of present illness|hpi|(?:brief )?hospital course(?: by (?:issue|problem))?|"
               r"review of systems|ros|physical exam(?:ination)?|admission exam|impression|assessment(?: and plan)?",
}
HEADING = re.compile(r"^[ \t]*" + "(?:" + "|".join(
    f"(?P<{k}>{v})" for k, v in SECTIONS.items()) + r")[ \t]*:[ \t]*", re.I | re.M)
BREAK = re.compile(r"[.;!\n]\s*\n|\n\s*(?:[-*#•]|\d+[.)]\s)|[.!;]|\b(?:but|however|although|yet|except|"
                   r"subsequently|then)\b", re.I)
POST_BREAK = re.compile(r"[,./;!?\n]|\b(?:and|or|but|however|with|except)\b", re.I)
FAMILY = re.compile(r"\b(?:father|mother|sister|brother|grandmother|grandfather|parents?|siblings?|aunt|uncle|son|daughter|spouse|husband|wife|"
                    r"family (?:history|hx)|fhx)\b")
HISTORY = re.compile(r"\b(?:past medical (?:history|hx)|history of|hx of|prior history|previously had|"
                     r"remote|pmh[x]?|h/o|previous episode of)\b")
CONDITIONAL = re.compile(r"\b(?:if|should you|return (?:to|for)|call (?:the|your|for|us)|prn|as needed|"
                         r"in case of|watch for|monitor(?:ed|ing)? for|risk (?:of|for)|prevent(?:ion of)?|"
                         r"prophylaxis|precautions? for|notify|seek (?:medical|care))\b")
DOUBT = re.compile(r"\b(?:unlikely|likely|possibl[ey]|probab(?:le|ly)|question(?:able| of)?|suspect(?:ed)?|"
                   r"consider(?:ed)?|concern(?:ed)? for|concerning for|rule[ds]? out|evaluate for|"
                   r"cannot exclude|can.t exclude|(?:may|might|could|would|will) (?:have|develop|experience|be)|r/o|vs)\b|\?")
NEG = re.compile(r"\b(?:no(?!\s+(?:change|improvement|relief|resolution|response|worsening|increase))|"
                 r"den(?:y|ies|ied|ying)|negative for|without|never|none|free of|absence of|"
                 r"(?:not|didn.t|hasn.t|doesn.t|hadn.t) (?:having|have|had|reporting|report|develop|developed|noted|experiencing|experienced|complain|endorse|present|feel)|w/o)\b|(?:^|\s)\(-\)\s*$")
NEG_AFTER = re.compile(r"^\s*(?:[:=-]\s*)?(?:(?:was|is|were|are|has been)\s+)?"
                       r"(?:absent|denied|none|no|negative|not (?:present|reported|seen|noted)|ruled out|excluded)\b")
AFFIRM = re.compile(r"\b(?:develop(?:ed|s|ing)?|report(?:ed|s|ing)?|complain(?:ed|s|ing)? of|c/o|"
                    r"endors(?:e[ds]?|ing)|admitted (?:for|with)|noted (?:to have|with)|found (?:to have|with)|"
                    r"experienced|had|has|having|notable for|significant for|positive for|worsening|persistent|"
                    r"new onset|present(?:s|ing|ed)? (?:for|with)|suffered from|now with|complicated by|"
                    r"due to|treated for)\b|\(\+\)")
AFFIRM_AFTER = re.compile(r"^\s*(?:(?:was|is|has|had)\s+)?(?:improved|developed|resolved|persisted|"
                           r"treated|present|noted|documented|on admission|to \d)\b")


def catalog(folder):
    """Only use a separate public terminology run. Never query a service during a clinical scan."""
    summary = json.loads((folder / "summary.json").read_text())
    if summary["mapping_sha256"] != digest(folder / "mapping.csv"):
        raise ValueError("术语清单校验失败")
    with PANEL.open(encoding="utf-8") as f:
        expected = {r["item"]: r["phenotype"] for r in csv.DictReader(f)}
    with (folder / "mapping.csv").open(encoding="utf-8-sig") as f:
        data = list(csv.DictReader(f))
    if len(data) != len(expected) or {r["item"]: r["phenotype"] for r in data} != expected:
        raise ValueError("请选择 notes_terms.csv 对应的公开术语批次")
    known = {}
    for r in data:
        key, code = r["item"], r["hpo_id"]
        ev = json.loads((folder / "evidence" / (key + ".json")).read_text())
        if not (re.fullmatch(r"HP:\d{7}", code) and ev["item"] == key and ev["term"] == expected[key]
                and r["status"] == ev["status"] == "suggested" and ev["hpo_id"] == code
                and r["name"] == ev["definitions"][code]["name"] == expected[key]
                and "HP:0000118" in ev["ancestor_ids"]):
            raise ValueError(f"缺少已核验的公开术语 {key}")
        known[key] = dict(name=r["name"], code=code, zh=r["zh"], evidence=ev)
    return known


def matcher(known):
    by_name = {}
    for key, info in known.items():
        name = info["name"]
        for label in [name, *VARIANTS.get(name, [])]:
            if by_name.setdefault(label.lower(), key) != key:
                raise ValueError("歧义别名，不能自动对齐")
    names = [re.escape(s).replace(r"\ ",r"\s+") for s in sorted(by_name, key=len, reverse=True)]
    return re.compile(r"\b(?:" + "|".join(names) + r")\b", re.I | re.ASCII), by_name


def classify(section, before, after):
    """Classify a mention in its local scope. A positive cue is a candidate, not a clinical assertion."""
    left = " ".join(BREAK.split(before.lower())[-1].split())
    # Reset at a new present-tense clause, not inside "never developed" or "mother developed".
    left = re.split(r",\s*(?=(?:now |present(?:s|ed|ing) with|developed|endorses|reports|patient |pt ))", left)[-1]
    left = re.sub(r"\b(?:\d+|one|two|three|four|several)[ -](?:hours?|days?|weeks?) history of\b",
                  "reported", left)
    right = after.lower()
    post = POST_BREAK.split(right, 1)[0]
    if section in {"instruction", "medication", "family_history"}:
        return section
    if section == "unknown":
        return "review"
    if FAMILY.search(left):
        return "family_history"
    if CONDITIONAL.search(left) or re.match(r"^[ \t]*(?:prophylaxis|precautions?|prn|as needed)\b", post):
        return "instruction"
    if re.search(r"\b(?:cannot|can.t|could not|not)\s+(?:be\s+)?(?:rule[ds]? out|exclude[ds]?)\b", left):
        return "uncertain"
    if re.search(r"\b(?:no change in|no improvement in|not only)\b", left):
        return "review"
    if NEG.search(left) or NEG_AFTER.match(post) or re.match(r"^\s*[- ]free\b", post):
        return "negated"
    if DOUBT.search(left) or re.match(r"^[ \t]*(?:\?|(?:is |was )?(?:possible|unlikely|suspected))", right):
        return "uncertain"
    if re.search(r"\b(?:prn|as needed|precautions?)\b",post):
        return "instruction"
    if re.match(r"^\s*(?:has been |was |is )?(?:not excluded|not ruled out|cannot be excluded|cannot be ruled out)", right):
        return "uncertain"
    if section == "history" or HISTORY.search(left):
        return "history"
    if section == "other":
        return "review"
    if section in {"complaint", "diagnosis"}:
        return "candidate"
    if section == "current" and (AFFIRM.search(left) or AFFIRM_AFTER.match(post)
                                 or (len(left) < 4 and re.match(r"^\s*:", post))):
        return "candidate"
    return "review"


def mentions(text, token):
    regex, by_name = token
    heads = list(HEADING.finditer(text))
    for i, head in enumerate([None] + heads):
        start = head.end() if head else 0
        end = heads[i].start() if i < len(heads) else len(text)
        section = head.lastgroup if head else "unknown"
        for m in regex.finditer(text, start, end):
            phrase = " ".join(m.group().lower().split())
            status = classify(section, text[max(start, m.start()-220):m.start()],
                              text[m.end():min(end, m.end()+75)])
            yield by_name[phrase], m.start(), m.end(), section, status, phrase


def reduce_status(states):
    kinds = set(states)
    if "candidate" in kinds:
        if kinds & {"negated","uncertain"}:
            return "conflict"
        return "candidate"
    return next(iter(kinds)) if len(kinds) == 1 else "multiple_exclusions"


STATES = ("candidate", "negated", "uncertain", "history", "family_history",
          "instruction", "medication", "review", "conflict", "multiple_exclusions")


def scan(path, known, detail=None):
    """No patient or note identifiers, text, or timestamps in outputs. Rows are 1-based data records."""
    token = matcher(known)
    terms = {key: Counter() for key in known}
    counts, contexts = Counter(), Counter()
    csv.field_size_limit(32 * 1024 * 1024)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or reader.fieldnames.count("text") != 1:
            raise ValueError("无法定位唯一文书正文列")
        for row_number, row in enumerate(reader, start=1):
            counts["notes"] += 1
            text = row["text"]
            if not text or not text.strip():
                counts["empty"] += 1
                continue
            grouped = defaultdict(list)
            for key, a, b, section, status, phrase in mentions(text, token):
                grouped[key].append((status, section, a, b, phrase))
                terms[key]["mentions"] += 1
                contexts[status] += 1
            counts["notes_with_hits"] += bool(grouped)
            has_candidate = False
            for key, hits in grouped.items():
                result = reduce_status(h[0] for h in hits)
                stat = terms[key]
                stat["literal_notes"] += any(h[4] == known[key]["name"].lower() for h in hits)
                stat["notes"] += 1
                stat[result] += 1
                has_candidate |= result == "candidate"
                if detail is not None:
                    for status, section, a, b, _ in hits:
                        detail.writerow([row_number, key, a, b, section, status, result,
                                         known[key]["code"] if result == "candidate" and status == "candidate" else ""])
            counts["notes_with_candidate"] += has_candidate
    if not counts["notes"]:
        raise ValueError("文书表为空")
    assert all(r["notes"] == sum(r[t] for t in STATES) for r in terms.values())
    counts["mentions"] = sum(contexts.values())
    counts["note_term_pairs"] = sum(r["notes"] for r in terms.values())
    return dict(counts), dict(contexts), terms


def run_k29(reference=None, relations=False):
    start = monotonic()
    path = LABS.parent / NOTES
    pin = json.loads(PINS.read_text())[NOTES]
    if digest(path) != pin:
        raise SystemExit("文书与 K29 固定清单指纹不一致，已停止。")
    directory = reference or CATALOG
    if not (directory / "summary.json").is_file():
        raise SystemExit("先用 --lookup --relations --csv hpo_agent/notes_terms.csv 核验公开词表，再用 --catalog 指定结果目录。")
    known = catalog(directory)
    if relations and not all(x["evidence"].get("relation_status") == "complete" and
                             set(x["evidence"].get("relations", {})) == {"parents", "children"}
                             for x in known.values()):
        raise SystemExit("术语批次未包含完整的直接上下级，请用 --relations 重新准备公开词表。")
    dest = ROOT / "output" / "notes" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest.mkdir(mode=0o700, parents=True)
    print("本地分析 K29 出院小结，未启动模型或外部请求。结果目录", dest, flush=True)
    with (dest / "local_index.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_record", "item", "start", "end", "section", "mention_status", "note_status", "hpo_id"])
        counts, contexts, terms = scan(path, known, writer)
    if digest(path) != pin:
        raise SystemExit("处理期间文书已变化，本次结果无效。")
    with (dest / "mapping.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["item","phenotype","zh","term_hpo_id","mentions","literal_notes","notes",*STATES])
        for key, x in known.items():
            writer.writerow([key, x["name"], x["zh"], x["code"],
                             *(terms[key][t] for t in ("mentions","literal_notes","notes",*STATES))])
    with (dest / "hpo_input.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["item","phenotype","assertion"])
        writer.writerows([k, v["name"], "present"] for k, v in known.items() if terms[k]["candidate"])
    if relations:
        save(dest / "knowledge.json", {
            k: dict(code=x["code"], name=x["name"], relations=x["evidence"]["relations"],
                    sources=[q for q in x["evidence"]["requests"] if q["action"] in {"parents","children"}])
            for k, x in known.items() if terms[k]["candidate"]})
    summary = dict(mode="local_notes", model_requests=0, external_requests=0, source_sha256=pin,
                   vocabulary_sha256=digest(PANEL), code_sha256=digest(Path(__file__)),
                   catalog_sha256=digest(directory / "mapping.csv"), catalog_size=len(known),
                   terms_with_candidate=sum(r["candidate"] > 0 for r in terms.values()),
                   counts=counts, mentions_by_status=contexts,
                   note_terms_by_status={t:sum(r[t] for r in terms.values()) for t in STATES},
                   duration_seconds=round(monotonic()-start, 2),
                   output_sha256={f.name:digest(f) for f in sorted(dest.iterdir()) if f.is_file()})
    save(dest / "summary.json", summary)
    print("文书", counts["notes"], "有候选的文书", counts["notes_with_candidate"],
          "有候选的表型", summary["terms_with_candidate"], "结果", dest / "mapping.csv")
    return dest
