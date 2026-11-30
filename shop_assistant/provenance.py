"""Check numerical claims against the business evidence in one run."""

import re
import unicodedata
from collections import defaultdict
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP


_NUMBER = r"(?:(?<!\d)[+−-](?!\d{1,2}[:点时]|\d{4}[-/.年]))?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_PERIOD = r"(?:凌晨|早上|上午|中午|下午|晚上)"
_CLOCK_PART = r"(?:\d{1,2}|[零一二两三四五六七八九十]{1,3})"
_CLOCK_MINUTE = r"(?:半|一刻|三刻|" + _CLOCK_PART + r"分)"
_CLOCK_WORD = _CLOCK_PART + r"\s*[点时]" + _CLOCK_MINUTE + "?"
_COLON_CLOCK = r"\d{1,2}:\d{2}(?::\d{2})?"
_TOKENS = re.compile(
    r"(?P<date>(?:\d{4}\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*\d{1,2}\s*[日号]?|\d{1,2}\s*月\s*\d{1,2}\s*(?:[日号]|(?=\s*(?:到|至|~|[-–—])))))"
    + r"|(?P<clock>" + _PERIOD + r"\s*(?:" + _COLON_CLOCK + "|" + _CLOCK_WORD + ")|"
    + _COLON_CLOCK + r"|\d{1,2}\s*[点时]" + _CLOCK_MINUTE + "?|"
    + _CLOCK_PART + r"[点时]" + _CLOCK_MINUTE + ")"
    + r"|(?P<number>" + _NUMBER + r")(?:\s*(?P<percent>%))?"
)
_BARE_RANGE_HOUR = re.compile(r"\s*[-–—~至到]\s*(?:" + _PERIOD + r"\s*)?" + _CLOCK_WORD)
_COVERAGE_CONTEXT = re.compile(r"(?:覆盖率?|coverage)\s*(?:为|有|达到|约|是|仅|=|:|\s)*$", re.I)
_DECLINE_CONTEXT = re.compile(r"(?:少卖|减少|下降|下滑|降幅|降低|跌幅|跌|少了|掉)\s*(?:了|约|为|达|:|\s)*$")
_ESTIMATE_FIELDS = {"estimated_recoverable_cups", "estimated_recoverable_cups_per_day",
                    "recoverable_cups_estimate"}
_APPROX_BEFORE = re.compile(r"(?:大约|约为|约|大概|接近|近)\s*$")
_CAUSE = re.compile(r"导致|造成|致使|带来|归因|归咎|归于|\b由于|由于|因为|所致|引起|使得|因此|"
                   r"(?:售罄|缺货|断货|价格|涨价|转化|流量|供给|库存|优惠券|券到期)[^，,；;。！？]{0,8}"
                   r"(?:损失|少卖|少了|占|带走|影响)")
_CLAUSE_STOP = re.compile(r"[，,；;。！？!?\n]")
_NEGATED_CAUSE = re.compile(r"(?:不能|不可|无法|尚难|难以|不(?:代表|等于|足以|宜|能))[^，,；;。！？]{0,18}$")
_CN_DIGITS = {ch: n for n, ch in enumerate("零一二三四五六七八九")}
_CN_DIGITS.update({"〇": 0, "两": 2})
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000}
_CN_AMOUNT = r"[零〇一二两三四五六七八九十百千万亿]+(?:点[零〇一二三四五六七八九]+)?"
_CN_QUANTITY = re.compile(r"(?P<pct>百分之)(?P<pct_sign>负)?(?P<pct_n>" + _CN_AMOUNT
                          + r")|(?P<sign>负)?(?P<n>" + _CN_AMOUNT
                          + r")(?=\s*(?:元|块钱|杯|次|分钟|天|%))")
_MONEY_FIELDS = {"margin_per_cup", "coupon_value", "face_value", "post_coupon_margin",
                 "coupon_cost_if_flat", "variable_cost", "net_receipt_before_coupon"}
_META_FIELDS = {
    "id", "run_id", "store", "product", "sku", "elapsed_ms", "duration_ms",
    "latency_ms", "source", "assumptions", "error", "message", "reason",
    "is_estimate", "metadata", "schema_version", "attempt", "retry_count",
}


def _normalized(value):
    return unicodedata.normalize("NFKC", str(value))


def normalize_text(text):
    """Normalize full-width characters and Chinese quantity words into Arabic digits."""
    return _CN_QUANTITY.sub(_quantity_digits, _normalized(text))


def _decimal(value):
    return Decimal(str(value).replace(",", "").replace("−", "-"))


def _quantity_digits(match):
    """Normalize written quantities with a unit; keep prose and clock words intact."""
    word, _, fraction = (match["pct_n"] or match["n"]).partition("点")
    if all(ch in _CN_DIGITS for ch in word):
        integer = "".join(str(_CN_DIGITS[ch]) for ch in word)
    else:
        total = section = digit = 0
        for ch in word:
            if ch in _CN_DIGITS:
                digit = _CN_DIGITS[ch]
            elif ch in ("万", "亿"):
                group = section + digit
                if ch == "亿":
                    total = (total + group) * _CN_UNITS[ch]
                else:
                    total += group * _CN_UNITS[ch]
                section = digit = 0
            else:
                section += (digit or 1) * _CN_UNITS[ch]
                digit = 0
        integer = str(total + section + digit)
    decimal = "." + "".join(str(_CN_DIGITS[ch]) for ch in fraction) if fraction else ""
    sign = "-" if match["sign"] or match["pct_sign"] else ""
    return sign + integer + decimal + ("%" if match["pct"] else "")


def _clock_part(word):
    if word.isdecimal():
        return int(word)
    digits = "零一二三四五六七八九"
    word = word.replace("两", "二")
    if "十" in word:
        tens, ones = word.split("十", 1)
        if len(tens) <= 1 and len(ones) <= 1 and "十" not in ones:
            return (digits.index(tens) if tens else 1) * 10 + (digits.index(ones) if ones else 0)
        return 99
    return int("".join(str(digits.index(character)) for character in word))


def _clock_keys(token, allow_ambiguous=False):
    parts = [_clock_part(part) for part in re.findall(_CLOCK_PART, token)]
    hour = parts[0]
    minute = parts[1] if len(parts) > 1 else 0
    for word, value in (("半", 30), ("一刻", 15), ("三刻", 45)):
        if word in token:
            minute = value
    second = parts[2] if len(parts) > 2 else 0
    if hour > 23 or minute > 59 or second > 59:
        return set()
    if re.search(r"下午|晚上|中午", token) and 1 <= hour < 12:
        hour += 12
    elif re.search(r"凌晨|上午|早上", token) and hour == 12:
        hour = 0
    keys = {(hour, minute, second)}
    if allow_ambiguous and not re.search(_PERIOD, token) and 1 <= hour < 12 and not token.startswith("0"):
        keys.add((hour + 12, minute, second))
    return keys


def _date_key(token):
    return tuple(int(part) for part in re.findall(r"\d+", token))


def _temporal_kind(match, text):
    if match.group("date"):
        return "date"
    if match.group("clock"):
        return "clock"
    if re.fullmatch(r"\d{1,2}", match.group()) and _BARE_RANGE_HOUR.match(text, match.end()):
        return "clock"
    return None


def _collect(value, field, facts):
    if field in _META_FIELDS or field.endswith(("_id", "_ms")) or value is None or isinstance(value, bool):
        return
    if "coverage" in field and isinstance(value, (dict, list, tuple)):
        return
    if isinstance(value, dict):
        if field in _ESTIMATE_FIELDS and value.get("is_estimate") and value.get("value") is not None:
            facts["estimated_cups"].add(_decimal(value["value"]))
        for key, item in value.items():
            child = field if key == "value" and field in _ESTIMATE_FIELDS else str(key).lower()
            _collect(item, child, facts)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _collect(item, field, facts)
        return

    text = _normalized(value)
    # A log can carry dates and clock times. Their individual digits and
    # arbitrary numbers in labels never become sales, costs, or visits.
    if isinstance(value, str):
        for match in _TOKENS.finditer(text):
            kind = _temporal_kind(match, text)
            if kind == "clock":
                facts["clock"].update(_clock_keys(match.group()))
            elif kind == "date":
                key = _date_key(match.group())
                facts["date"].update((key, key[-2:]))
        if not re.fullmatch(_NUMBER + r"%?", text):
            return
    try:
        number = _decimal(text.rstrip("%"))
    except InvalidOperation:
        return
    if not number.is_finite():
        return
    if "coverage" in field:
        facts["coverage_pct"].add(number if text.endswith("%") else number * 100)
    elif field.endswith("_pct") or text.endswith("%"):
        facts["pct"].add(number)
    else:
        facts["number"].add(number)
        if field in _MONEY_FIELDS or field.endswith("_contribution"):
            facts["money"].add(number)
        elif "cups" in field or field in ("change", "conv_per_100_avail_visits",
                                         "baseline_conv_in_sold_out_window"):
            facts["cups"].add(number)
        if "per_100" in field:
            facts["cups"].add(number)
            facts["pct"].add(number)
            facts["has_per_100"].add(True)


def _attributed_cups(text, start, end):
    """Catch a numeric assignment to a cause; keep measured totals and rates usable."""
    left = _CLAUSE_STOP.split(text[:start])
    right = _CLAUSE_STOP.split(text[end:], maxsplit=1)[0]
    clause = left[-1] + text[start:end] + right
    if not right.lstrip().startswith("杯"):
        return False
    cause = _CAUSE.search(clause)
    if cause:
        return not _NEGATED_CAUSE.search(clause[:cause.start()])
    # A causal subordinate clause can be separated from its count by a comma.
    if len(left) > 1 and re.match(r"\s*(?:因为|由于)", left[-2]):
        return bool(re.search(r"(?:少卖|少了|损失|减少|占)", left[-1]))
    return False


def verify_number_provenance(text, tool_records):
    """Return unmatched written claims, in first-seen order and without repeats.

    The caller provides records for this run only. Parameters describe what
    was requested. Only successful and partial results describe observations.
    Explicit yuan and cup amounts must come from corresponding business fields.
    Matching a number does not establish the truth of a causal interpretation.
    """
    facts = defaultdict(set)
    run_id = None
    mixed = False
    for record in tool_records:
        if record.get("run_id") is not None:
            if run_id is not None and run_id != record["run_id"]:
                raise ValueError("数字溯源需使用同一轮运行的证据")
            run_id = record["run_id"]
        _collect(record.get("params"), "", facts)
        if record.get("status") in ("success", "partial"):
            result = record.get("result")
            if isinstance(result, dict) and "mixed_signals" in result:
                mixed = result["mixed_signals"]
            _collect(result, "", facts)

    text = normalize_text(text)
    missing = []
    last_date_key = None
    last_date_end = -1
    for match in _TOKENS.finditer(text):
        token = match.group()
        kind = _temporal_kind(match, text)
        if kind == "clock":
            supported = bool(_clock_keys(token, allow_ambiguous=True) & facts["clock"])
        elif kind == "date":
            date_key = _date_key(token)
            supported = date_key in facts["date"]
            last_date_key = date_key
            last_date_end = match.end()
        else:
            before = text[:match.start()]
            number = _decimal(match.group("number"))
            if (not match.group("percent")
                    and last_date_key is not None
                    and number == number.to_integral_value()
                    and 1 <= int(number) <= 31
                    and (
                        re.match(r"\s*[日号]", text[match.end():])
                        or re.match(r"\s*(?:到|至|~|[-–—、])\s*\d{1,2}\s*[日号]", text[match.end():])
                    )):
                day = int(number)
                inherited = (
                    (last_date_key[0], last_date_key[1], day)
                    if len(last_date_key) == 3
                    else (last_date_key[0], day)
                )
                supported = inherited in facts["date"]
                last_date_end = match.end()
            else:
                if match.group("percent") and _COVERAGE_CONTEXT.search(before):
                    candidates = facts["coverage_pct"]
                elif not match.group("percent") and text[match.end():].lstrip().startswith(("元", "块钱")):
                    candidates = facts["money"]
                elif not match.group("percent") and text[match.end():].lstrip().startswith("杯"):
                    candidates = facts["cups"]
                else:
                    candidates = facts["pct" if match.group("percent") else "number"]
                supported = number in candidates
                if not supported and candidates is facts["cups"]:
                    after = text[match.end():].lstrip()
                    if _APPROX_BEFORE.search(before) or re.match(r"杯\s*左右", after):
                        # Use the stated precision only for an explicitly qualified estimate.
                        precision = Decimal(1).scaleb(number.as_tuple().exponent)
                        supported = any(estimate.quantize(precision, rounding=ROUND_HALF_UP) == number
                                        for estimate in facts["estimated_cups"])
                if number >= 0 and _DECLINE_CONTEXT.search(before):
                    supported = supported or -number in candidates
                if number == 100 and (before.endswith("/") or before.endswith("每")) and facts["has_per_100"]:
                    supported = True
                if mixed and _attributed_cups(text, match.start(), match.end()):
                    supported = False
        if not supported and token not in missing:
            missing.append(token)
    return missing
