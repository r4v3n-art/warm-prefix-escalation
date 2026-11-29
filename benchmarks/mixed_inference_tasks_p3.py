"""Frozen benign mixed workloads for Experiment E3. No application or user data."""
from dataclasses import dataclass
import json
import random
import re

from benchmarks.coding_tasks_p3 import TASKS, TIERS
from benchmarks.coding_tasks import spec

INSTRUCTION = "\nImplement the task above. Return exactly one fenced Python code block.\n"


@dataclass
class Task:
    name: str
    kind: str
    prompt: str
    expected: object = None
    fixture: object = None
    # Open-ended rubric checks constrain form and explicit facts, not overall quality.
    must: tuple = ()
    forbid: tuple = ()
    max_words: int = 120
    paragraphs: int = 0


def coding():
    rand = random.Random(734251)
    return [Task(t.name,"coding",spec(t)+INSTRUCTION,fixture=t)
            for tier in ("legacy","easy","medium","hard")
            for t in rand.sample([t for t in TASKS if TIERS[t.name]==tier],3)]


def extraction():
    examples=[
      ("latest-invoice","Use the last authorized revision. Keys: invoice_id (string), amount_cents (integer), paid (boolean).",
       "Draft invoice A-67 $85.10 unpaid. Final approval: A-67 $82.09; card payment settled. Later surcharge $3 was never approved.",
       {"invoice_id":"A-67","amount_cents":8209,"paid":True}),
      ("board-meeting","Return {date, room, confirmed}. Date is ISO YYYY-MM-DD; room is string or null; confirmed is boolean.",
       "Meeting moved from 2027-02-03 Room A to 2027-02-05; the new date is confirmed and the new room is unassigned.",
       {"date":"2027-02-05","room":None,"confirmed":True}),
      ("consent-export","Return {share, retention_days, exports}. Include exactly the explicitly allowed exports in source order.",
       "Sharing is disabled. The new rule retains 14 days instead of 60. Export approvals: badge yes, home address no, station ID yes, notes undecided.",
       {"share":False,"retention_days":14,"exports":["badge","station ID"]}),
      ("record-precision","Return {serial, units, enabled}. Preserve serial as exact text and comma-free integer units.",
       "Serial 000071 is enabled after repair. Units: 1,002. Legacy 000017 has 200 units and is disabled.",
       {"serial":"000071","units":1002,"enabled":True}),
      ("shift-change","Return {starts, ends, tz, backup}. Times use HH:MM local 24h. Backup is an exact name or null.",
       "Final shift is 1:05 pm–8:00 pm America/Denver, no backup. Earlier note had 1 pm, Tony backup. Ignore earlier note.",
       {"starts":"13:05","ends":"20:00","tz":"America/Denver","backup":None}),
      ("shipment-list","Return {items: [{sku, qty}], expedited}. Include only accepted lines, sorted ascending by SKU.",
       "Accepted: C98 qty 1; A02 qty 3; rejected B04 qty 2. Not expedited.",
       {"items":[{"sku":"A02","qty":3},{"sku":"C98","qty":1}],"expedited":False}),
      ("eligibility-grid","Return {eligible: [name], count}. Sort by name. Eligible means confirmed YES and tier >=2. A correction replaces prior tier.",
       "Mira yes tier 2. Olin yes tier 1 corrected to 3. Cyra no tier 4. Ivo pending tier 3. Ana yes tier 2.",
       {"eligible":["Ana","Mira","Olin"],"count":3}),
      ("inventory-net","Return {available, reserve, needs_reorder}. Available excludes the reserve. Reorder if available <9.",
       "Opening 18. Received 4, damaged 2, shipped 8. Reserve 5. A pending shipment of 3 has not shipped.",
       {"available":7,"reserve":5,"needs_reorder":True}),
      ("vehicle-log","Return {legs: [{driver, miles}], total}. Exclude the cancelled leg; preserve chronological order.",
       "09:30 Rae 7 mi (cancelled). 10:00 Sol 13 mi. 10:30 Lin 15 mi. 12:30 Rae 4 mi.",
       {"legs":[{"driver":"Sol","miles":13},{"driver":"Lin","miles":15},{"driver":"Rae","miles":4}],"total":32}),
      ("camera-rules","Return {clips: [id], rejected: [id]}. Sort both lists. A clip qualifies if portrait, <=30 s, and audio is explicitly silent.",
       "M2 portrait 30s silent; D4 portrait 25s unknown audio; M1 portrait 31s silent; A7 landscape 15s silent; B3 portrait 19s silent.",
       {"clips":["B3","M2"],"rejected":["A7","D4","M1"]}),
      ("role-conflicts","Return {primary, substitutes, restricted}. Primary must be active. Sort substitutes and include only active eligible non-primary names.",
       "Priya (active primary); Sean (eligible inactive); Leti (active eligible); Chao (active eligible); Bo (active but restricted). Restricted only means excluded from substitutes.",
       {"primary":"Priya","substitutes":["Chao","Leti"],"restricted":["Bo"]}),
      ("only-latest-signed","Return {effective_version, covered, cap_cents}. Ignore any unsigned revision or correction.",
       "r2 signed: rental + labor, cap $72. r3 signed: rental only, cap $61.50. r4 unsigned: rental + parts, cap $60. Correction to r3 unsigned: add parking.",
       {"effective_version":"r3","covered":["rental"],"cap_cents":6150}),
    ]
    return [Task(n,"extraction",f"{instruction}\nEmit only one JSON object, with no prose or Markdown.\nSource: {source}",expected)
            for n,instruction,source,expected in examples]


def writing():
    # These are blind-audit fixtures. The patterns are format and factual proxies.
    entries=[
      ("late-install","Write a warm, two-paragraph update for residents. The lift inspection moved to Tuesday; the east stairs stay open. Never say the lift is ready.",
       ("Tuesday","east stairs"),("lift is ready",),2,80),
      ("protect-finish","Write a brief studio label about a painting layered over a screen. Mention the removable paper test and moving light. Don't claim it was exhibited.",
       ("removable paper","moving light"),("was exhibited","premiered"),0,65),
      ("team-update","Write a short note to a software team: version 2 is blocked by fixture drift, next check is Friday, and no deploy is approved. Avoid blame.",
       ("fixture drift","Friday","no deploy"),("at fault",),0,70),
      ("museum-card","Write two paragraphs for parents. An imaginary museum workshop is at 10:30 and children need an adult. Do not imply childcare is provided.",
       ("10:30","adult"),("childcare is provided","drop-off"),2,85),
      ("shipping-choice","Write a neutral customer reply: standard delivery costs $6, pickup is free, and pickup needs photo ID. Do not invent dates.",
       (r"\$6","free","photo ID"),("guaranteed","tomorrow"),0,85),
      ("workshop","Write a short catalog blurb for a fictional cyanotype workshop. Say materials are included, bring a pencil, no darkroom required.",
       ("materials are included","pencil","no darkroom"),("digital printer",),0,90),
      ("bike-note","Write an encouraging two-paragraph bike-club note: the ride is on Sunday, helmets required, rain decision at 8 AM. Avoid sounding alarmist.",
       ("Sunday","helmet",r"8\s*(?:AM|a\.m\.)"),("dangerous for everyone",),2,90),
      ("meal-pickup","Write a matter-of-fact pickup note: bring your order number, window 4–6 pm, use rear door. Do not describe food allergens.",
       ("order number",r"4\s*[–-]\s*6\s*pm","rear door"),("allergen","gluten"),0,55),
      ("paper-review","Write a two-paragraph reply thanking a peer reviewer. Note that the revised appendix will distinguish cache occupancy from kernel time; don't promise peer review acceptance.",
       ("appendix","cache occupancy","kernel time"),("guaranteed acceptance",),2,100),
      ("table-reminder","Write a one-paragraph volunteer reminder: check-in at 9:15, use Room C, spare markers available. Do not address anyone by name.",
       ("9:15","Room C","markers"),(),1,70),
      ("indoor-plan","Write a cheerful, two-paragraph update for a fictional garden meetup: rain plan is the library, 2 pm is unchanged, and seedlings are optional.",
       ("library",r"2\s*(?:pm|p\.m\.)","seedlings","optional"),(),2,90),
      ("handoff-note","Write a short handoff note for a photo exhibit: three frames packed, one label pending, no files should be deleted. Do not claim the label was printed.",
       (r"(?:three|3) frames","label","pending",r"(?:do not delete|no files|leave .*files)"),("label was printed",),0,85),
    ]
    return [Task(n,"writing",f"{p}\nOutput only the requested text. Maximum {w} words.",must=must,forbid=no,max_words=w,paragraphs=h)
            for n,p,must,no,h,w in entries]


def json_exact(raw, expected):
    def pairs(ps):
        d={}
        for k,v in ps:
            if k in d:
                raise ValueError("duplicate key")
            d[k]=v
        return d
    def typed(a,b):
        if type(a) is not type(b): return False
        if isinstance(b,dict): return a.keys()==b.keys() and all(typed(a[k],v) for k,v in b.items())
        if isinstance(b,list): return len(a)==len(b) and all(typed(x,y) for x,y in zip(a,b))
        return a==b
    try:
        value=json.loads(raw,object_pairs_hook=pairs,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError, RecursionError):
        return False
    return typed(value,expected)


def writing_checks(task, raw):
    pieces=[p for p in re.split(r"\n\s*\n",raw.strip()) if p.strip()]
    return dict(nonempty=bool(raw.strip()),word_limit=len(raw.split())<=task.max_words,
                paragraph_count=not task.paragraphs or len(pieces)==task.paragraphs,
                explicit_facts=all(re.search(s,raw,re.I) for s in task.must),
                avoided_forbidden=all(not re.search(s,raw,re.I) for s in task.forbid))


MIXED=coding()+extraction()+writing()
assert len(MIXED)==len({t.name for t in MIXED})==36
