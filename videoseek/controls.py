"""Conservative binding of explicitly named objects to visible interface text."""

import re
import unicodedata

MARK = re.compile(
    r"(?:单号|编号|(?<![A-Za-z])(?:ID|Order\s*(?:No\.?|#)))"
    r"\s*[:：#]?\s*([a-zA-Z0-9][a-zA-Z0-9_-]{2,47})(?![a-zA-Z0-9_-])",
    re.IGNORECASE,
)
FIELD = re.compile(
    r"^(?:是|为|从|修改|变更|前后|改成|选[的择]|一开始|起初|原先|先选|[，,、?？]|$)"
)
TITLE = re.compile(r"^(?:录屏|视频|中|时|的录屏|的界面|最初|最后|最终|提交|页面)")
WIDGET = re.compile(
    r"通知|导航|点击|提醒|返回|未读|^(?:查看|打开|更改|编辑)(?:详情|选项|信息)$"
)


def ids(text):
    text = unicodedata.normalize("NFKC", text)
    return {k.upper() for k in MARK.findall(text)}


def visible(row, minimum=0.0):
    if not row.get("regions"):
        return ids(" ".join(row["lines"]))
    parts = [
        word["text"] if word["confidence"] >= minimum else "?"
        for word in row["regions"]
    ]
    return ids(" ".join(parts))


def relevant(rows, question):
    """Never combine rows from different jobs. A row with two IDs is ambiguous."""
    wanted = ids(question)
    if not wanted:
        return rows
    if len(wanted) > 1:
        return []
    return [r for r in rows if visible(r) == wanted and visible(r, 0.85) == wanted]


def reliable_field(question, label, value):
    """Require an explicit field in the question, distinct from a page or navigation title."""
    if WIDGET.search(value):
        return False
    tail = question.rsplit(label, 1)[-1].lstrip()
    return bool(FIELD.search(tail) and not TITLE.search(tail))


def implied_field(question, label, lines):
    """Only accept a compatible field type or an explicit reference to this form."""
    if re.search(r"哪场|哪一场|时间|几点|时段", question):
        return bool(re.search(r"场次|时段|时间|日期", label))
    if not re.search(r"哪一项|哪项|哪个选项", question):
        return False
    # If the question names a specific field after the page title, do not
    # silently substitute the only changing field when the requested one is absent.
    return any(
        len(title) >= 2
        and title != label
        and re.search(
            re.escape(title) + r"(?:时|中|里)?[，, ]*(?:先选|最初|一开始|起初|原来)",
            question,
        )
        for title in lines
    )


def direction(rows, goal, labels, results, confirms, inflight):
    """Use the time of the requested object, not a progress indicator for a different one."""
    if not rows:
        return "more", None
    if goal == "combined":
        if results:
            return "earlier", results[-1][1]["at"]
        if labels:
            return "later", rows[-1]["at"]
        if any(inflight.search(word) for row in rows for word in row["lines"]):
            return "nearby", rows[-1]["at"]
        return "later", rows[-1]["at"]
    if goal == "result":
        return "later", rows[-1]["at"]
    if goal == "change" and labels and not any(confirms(r) for r in rows):
        return "later", rows[0]["at"]
    return "earlier", rows[0]["at"]
