"""Text rules: words, sentences, headers and question words.

These are the exact rules the evaluated model used, with today's defaults fixed (unicode words, a sentence break after
citation marks, abbreviation-aware sentence splitting, 'Title:' headers, glued word units).
"""
import re

# ---------------------------------------------------------------- question words

STOP = set("""a about above after again against all am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other our
ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they
this those through to too under until up very was we were what when where which while who whom why will with would you
your yours yourself yourselves also get got currently many much ever""".split())
ASSISTANT_DIRECTED = re.compile(r"\b(you|your|yours)\b|\bour\s+(previous|last|earlier|past)\s+(conversation|chat|discussion)"
                                r"|\bwe\s+(discussed|talked|chatted|spoke)\b", re.I)
CONTENT = re.compile(r"[^\W_](?:[^\W_]|['-])*")


def stem(w):
    w = w.lower()
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content_words(text):
    return {stem(w) for w in CONTENT.findall(text) if w.lower() not in STOP and len(w) > 1}


# ---------------------------------------------------------------- words and sentences

LETTER = r"[^\W\d_]"
WORD = re.compile(r"\$?\d[\d,.:/]*\d%?|\$?\d%?|" + LETTER + r"(?:" + LETTER + r"|['’\-])*" + LETTER + "|" + LETTER)
SENT_BREAK = re.compile(r"(?<=[.!?])(?:\[\d{1,3}\])*\s+|\n+")
# A period after an initial, a dotted acronym or a common abbreviation does not end a sentence ("directed by D. Ross
# Lederman", "Col. Gage", "U.S. Army", "St. Louis", "Jan. 5").
ABBREV = re.compile(r"(?:^|[\s(\"'])(?:[A-Z]|(?:[A-Za-z]\.)+[A-Za-z]|Mr|Mrs|Ms|Dr|St|Jr|Sr|Col|Gen|Lt|Capt|Sgt|Rev|Prof|Mt|Ft|"
                    r"Gov|Sen|Rep|Hon|Fr|Adm|Maj|Brig|No|Nos|Vol|vs|Inc|Ltd|Co|Corp|Bros|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|"
                    r"Sept|Oct|Nov|Dec|ca|approx|al)\.$")
_HEADER_LINE = re.compile(r"^\[Source: (.*?)\]|^([^\n:]{1,100}?):\s")
ROLE = re.compile(r"^(user|assistant): ?", re.M)

PREP = set("""about above across after against along among around at before behind below beneath beside between beyond by
down during except for from in inside into like near of off on onto out outside over past since through throughout till to
toward towards under until up upon via with within without per""".split())
CONJ = set("and or but so because while although though if unless whereas nor yet then than as".split())
RELPRON = set("which who whom whose that where".split())
NEG = set("not never no n't nothing none nobody neither cannot".split())
DET = set("a an the my your his her our their its this that these those some any each every".split())
FUNC = STOP | PREP | CONJ | RELPRON | DET | set("user assistant i'm i've i'd i'll it's that's there's".split())
UNIT_NEG = NEG | {"without"}  # negations count as content in word units
SELF_Q = re.compile(r"\b(i|my|me|mine|myself|i'm|i've|i'd)\b", re.I)


def is_number(w):
    return bool(re.match(r"^\$?\d", w))


def is_content(w):
    return w.lower() not in FUNC and (len(w) > 1 or is_number(w))


def header_of(first_line):
    """(header, end offset) of a passage's first line: '[Source: X]', or a 'Title:' / 'Speaker:' / 'user:' prefix. A
    prefix counts when it has at most 12 words and no sentence ends inside it ("Howard W. Koch:"); ('', 0) if none."""
    m = _HEADER_LINE.match(first_line)
    if not m:
        return "", 0
    if m.group(1) is not None:
        return m.group(1), m.end()
    h = m.group(2).strip()
    if not h or len(h.split()) > 12 or re.search(r"[!?]\s", h):
        return "", 0
    for b in re.finditer(r"\.\s", h):  # a period inside must be an initial or abbreviation ("Howard W. Koch")
        if not ABBREV.search(h[max(0, b.start() - 11):b.start() + 1]):
            return "", 0
    return h, m.end()


# Tool outputs (file views, grep hits, logs, diffs) are read in lines, never split inside a line; a line over LINE_MAX
# characters is cut at its last space or comma before LINE_MAX (a hard cut if it has none). Only passages that start
# with the tool-output header use this; every other passage keeps sentence units.
TOOL_HEADER = re.compile(r"\[Tool output(?::[^\]\n]*)?\]\n")
LINE_MAX = 400


def tool_item(item):
    return TOOL_HEADER.match(item) is not None


def item_lines(item):
    """[(None, start, end)] line units of a tool output: non-blank lines, long ones cut (see TOOL_HEADER)."""
    out = []
    for m in re.finditer(r"[^\n]+", item):
        s, e = m.start(), m.end()
        while e - s > LINE_MAX:
            seg = item[s:s + LINE_MAX]
            cut = max(seg.rfind(" "), seg.rfind(","))
            cut = s + cut + 1 if cut > 0 else s + LINE_MAX
            if item[s:cut].strip():
                out.append((None, s, cut))
            s = cut
        if item[s:e].strip():
            out.append((None, s, e))
    return out


def item_sentences(item):
    """[(role, start, end)] sentences in passage character coordinates; role from the latest 'user:'/'assistant:' line.
    A tool output (TOOL_HEADER) gets line units instead (item_lines)."""
    if tool_item(item):
        return item_lines(item)
    roles = [(m.start(), m.group(1)) for m in ROLE.finditer(item)]
    out, start = [], 0
    bounds = [(m.start(), m.end()) for m in SENT_BREAK.finditer(item)
              if "\n" in m.group(0) or not ABBREV.search(item[max(0, m.start() - 12):m.start()])]
    bounds.append((len(item), len(item)))
    for bs, be in bounds:
        if bs > start:
            role = None
            for pos, r in roles:
                if pos <= start:
                    role = r
            s = start
            m = ROLE.match(item, s)
            if m:
                s = m.end()
            if s < bs:
                out.append((role, s, bs))
        start = be
    return out


def sentences_in(item, a, b):
    """(start, end, role) of the non-blank sentences of item[a:b]."""
    return [(s, e, role) for role, s, e in item_sentences(item) if s >= a and e <= b and item[s:e].strip()]


def perspective(question):
    """'self' when the question is about the user (I/my/me) and does not address the assistant; else 'other'."""
    return "self" if SELF_Q.search(question) and not ASSISTANT_DIRECTED.search(question) else "other"
