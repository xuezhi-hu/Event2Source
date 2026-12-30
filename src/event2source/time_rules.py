"""Resolve explicit calendar expressions against the appropriate conversation date."""

import calendar
from datetime import date, timedelta
import re

from .history import stamp


NUMBERS = {word: n for n, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
)}
MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
MONTH = "|".join(MONTHS)
COUNT = r"(?:\d{1,5}|" + "|".join(NUMBERS) + r")"
CALENDAR = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{4}/\d{1,2}/\d{1,2}|(?<!/)\d{1,2}/\d{1,2}(?:/\d{4})?(?![/\d])|(?:(?:" + MONTH + r") \d{1,2}(?:st|nd|rd|th)?(?:,? \d{4})?|\d{1,2}(?:st|nd|rd|th)? (?:" + MONTH + r")(?: \d{4})?)|"
    + COUNT + r" (?:days?|weeks?|months?|years?) (?:ago|from now)|"
    r"(?:last|this|next) (?:summer|winter|spring|fall|autumn|year|week|month|" + "|".join(calendar.day_name) + r")|"
    r"yesterday|today|tomorrow|recently|a while ago|earlier|later)\b|"
    r"\d{4}年\d{1,2}月\d{1,2}[日号]|(?<!\d)\d{1,2}月\d{1,2}[日号]|"
    r"(?:\d+|[一二三四五六七八九十两])天[前后]|今天|昨天|明天|上个?月|下个?月|上(?:周|星期)|下(?:周|星期)|去年|今年|明年", re.I
)
RELATIONAL = re.compile(
    r"\b(?:(?:day|week|month|weekend) (?:after|before) (?!today\b|yesterday\b|tomorrow\b|last\b|next\b|this\b))[^.!?]{1,100}|"
    r"\b(?:after|before) (?:my|our|that|the) [^.!?]{1,85}|"
    r"\b(?:after|before|since|until) (?:I|we|you|he|she|they)\s+[^.!?]{1,85}|"
    r"(?:生日|旅行结束|事件发生)[后前](?:的第?[一二三四五六七八九十\d]+天)?", re.I
)
YEAR = re.compile(r"(?<=\bin )\d{4}\b|(?<=\bduring )\d{4}\b|\d{4}年(?!\d)", re.I)


def date_range(start, end, precision, expression):
    return dict(event_start=start.isoformat(), event_end=end.isoformat(),
                precision=precision, expression=expression)


def normalized_date(value):
    moment = stamp(value)
    return moment.date().isoformat() if moment else None


def temporal(expr, anchor):
    row = dict(expression=expr, event_start=None, event_end=None, precision="unknown")
    moment = stamp(anchor)
    if not moment:
        return row
    base = moment.date()
    e = expr.lower()
    first = last = None
    prec = "day"
    if e in ("yesterday", "today", "tomorrow"):
        first = last = base + timedelta(
            days={"yesterday": -1, "today": 0, "tomorrow": 1}[e]
        )
    elif e.endswith((" week", " month")):
        delta = {"last": -1, "this": 0, "next": 1}[e.split()[0]]
        if e.endswith("week"):
            first = base + timedelta(days=7 * delta - base.weekday())
            last = first + timedelta(days=6)
            prec = "week"
        else:
            n = base.year * 12 + base.month - 1 + delta
            first = base.replace(year=n // 12, month=n % 12 + 1, day=1)
            last = first.replace(day=calendar.monthrange(first.year, first.month)[1])
            prec = "month"
    elif e.startswith(("last ", "next ")) and e.split()[1] in [
        d.lower() for d in calendar.day_name
    ]:
        weekday = [d.lower() for d in calendar.day_name].index(e.split()[1])
        sign = -1 if e.startswith("last") else 1
        days = ((weekday - base.weekday()) * sign) % 7 or 7
        first = last = base + timedelta(days=sign * days)
    if first:
        row.update(event_start=str(first), event_end=str(last), precision=prec)
    return row


def _resolve(expression, anchor, infer_past_year=False, infer_planned_year=False):
    value = expression.lower()
    base = stamp(anchor)
    base = base.date() if base else None
    aliases = {"今天": "today", "昨天": "yesterday", "明天": "tomorrow", "上个月": "last month",
               "上月": "last month", "下个月": "next month", "下月": "next month", "上周": "last week",
               "上星期": "last week", "下周": "next week", "下星期": "next week", "去年": "last year",
               "今年": "this year", "明年": "next year"}
    value = aliases.get(value, value)
    explicit = (re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", value)
                or re.fullmatch(r"(\d{4})/(\d{1,2})/(\d{1,2})", value))
    slash = re.fullmatch(r"(\d{1,2})/(\d{1,2})(?:/(\d{4}))?", value)
    chinese = re.fullmatch(r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})[日号]", value)
    english = re.fullmatch(rf"({MONTH}) (\d{{1,2}})(?:st|nd|rd|th)?(?:,? (\d{{4}}))?", value)
    day_first = re.fullmatch(rf"(\d{{1,2}})(?:st|nd|rd|th)? ({MONTH})(?: (\d{{4}}))?", value)
    if explicit or chinese or english or day_first or slash:
        if slash:
            first, second, year = slash.groups()
            # Use either numeric ordering only when the day identifies it unambiguously.
            if (int(first) > 12) == (int(second) > 12):
                return None
            month, day = (second, first) if int(first) > 12 else (first, second)
        elif english:
            month, day, year = english.groups()
            month = MONTHS[month]
        elif day_first:
            day, month, year = day_first.groups()
            month = MONTHS[month]
        else:
            year, month, day = (explicit or chinese).groups()
        if not year and (not (infer_past_year or infer_planned_year) or not base):
            return None
        day = date(int(year) if year else base.year, int(month), int(day))
        if not year and ((infer_past_year and day > base) or (infer_planned_year and day < base)):
            return None
        resolved = date_range(day, day, "day", expression)
        return resolved if year else {**resolved, "year_inferred": True}
    year = re.fullmatch(r"(?:in |during )?(\d{4})年?", value)
    if year:
        n = int(year[1])
        return date_range(date(n, 1, 1), date(n, 12, 31), "year", expression)
    if not base:
        return None
    ago = re.fullmatch(rf"({COUNT}) (days?|weeks?|months?|years?) (ago|from now)", value)
    zh_ago = re.fullmatch(r"(\d+|[一二三四五六七八九十两])天([前后])", value)
    if ago or zh_ago:
        if ago:
            count, unit, direction = ago.groups()
            count = int(count) if count.isdigit() else NUMBERS[count]
            sign = -1 if direction == "ago" else 1
        else:
            count, direction = zh_ago.groups()
            count = int(count) if count.isdigit() else "零一二三四五六七八九十".index(count.replace("两", "二"))
            unit, sign = "day", -1 if direction == "前" else 1
        if unit.startswith(("day", "week")):
            day = base + timedelta(days=sign * count * (7 if unit.startswith("week") else 1))
            return date_range(day, day, "day", expression)
        # Month and year offsets are usually approximate in conversation.
        offset = base.year * 12 + base.month - 1 + sign * count * (12 if unit.startswith("year") else 1)
        year, month = offset // 12, offset % 12 + 1
        if unit.startswith("year"):
            return date_range(date(year, 1, 1), date(year, 12, 31), "year", expression)
        return date_range(date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1]), "month", expression)
    if value in {"last year", "this year", "next year"}:
        year = base.year + {"last": -1, "this": 0, "next": 1}[value.split()[0]]
        return date_range(date(year, 1, 1), date(year, 12, 31), "year", expression)
    # Seasons depend on hemisphere and convention. Preserve the expression.
    if value.split()[-1] in {"summer", "winter", "spring", "fall", "autumn"}:
        return None
    row = temporal(value, anchor)
    if row["event_start"]:
        return {**row, "expression": expression}
    return None


def time_metadata(text, anchor, ambiguous=False, infer_past_year=False, infer_planned_year=False):
    expressions = [match.group() for match in (*CALENDAR.finditer(text), *YEAR.finditer(text))]
    relational = [match.group() for match in RELATIONAL.finditer(text)]
    expressions = list(dict.fromkeys(relational + expressions))
    event_time = None
    if len(expressions) == 1 and not relational and not ambiguous:
        try:
            event_time = _resolve(expressions[0], anchor, infer_past_year, infer_planned_year)
        except (ValueError, OverflowError):
            pass
    return dict(event_time=event_time, time_expression=expressions[0] if len(expressions) == 1 else expressions or None,
                time_precision=event_time["precision"] if event_time else "unknown",
                time_resolution=("year_inferred" if event_time and event_time.get("year_inferred") else
                                 "rule_based" if event_time else "unresolved" if expressions else "absent"))
