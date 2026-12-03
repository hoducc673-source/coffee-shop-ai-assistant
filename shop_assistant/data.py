"""Deterministic quarter-hour order, traffic and availability records for the demo."""

from dataclasses import asdict, dataclass, replace
from datetime import date as calendar_date, timedelta
from typing import Optional, Tuple


STORE = "街角咖啡"
PRODUCT = "生椰拿铁"
# Local business dates in Asia/Shanghai. Both endpoints are included.
PERIOD_A = ("2026-11-16", "2026-11-20")
PERIOD_B = ("2026-11-23", "2026-11-27")
AFTERNOON = ("14:00", "16:00")
AVAILABLE = "available"
SOLD_OUT = "sold_out"
UNKNOWN = "unknown"


def _quarter_hour(value):
    """Validate a zero-padded local HH:MM quarter-hour boundary."""
    if (not isinstance(value, str) or len(value) != 5 or value[2] != ":"
            or not value[:2].isascii() or not value[:2].isdigit()
            or int(value[:2]) > 23 or value[3:] not in ("00", "15", "30", "45")):
        raise ValueError("时间须使用 15 分钟对齐的 HH:MM")


def _date(value):
    parsed = calendar_date.fromisoformat(value)
    if value != parsed.isoformat():
        raise ValueError("日期须使用 YYYY-MM-DD")
    return parsed


@dataclass(frozen=True)
class Bucket:
    store: str
    product: str
    channel: str
    date: str
    start: str
    cups: int
    visits: int
    availability: str

    def __post_init__(self):
        _date(self.date)
        _quarter_hour(self.start)
        if type(self.cups) is not int or type(self.visits) is not int:
            raise ValueError("杯数和访问次数必须为整数")
        if not 0 <= self.cups <= self.visits:
            raise ValueError("一单一杯样本要求 0 ≤ 杯数 ≤ 访问次数")
        if self.availability not in (AVAILABLE, SOLD_OUT, UNKNOWN):
            raise ValueError("未知的可售日志状态")
        if self.availability == SOLD_OUT and self.cups:
            raise ValueError("已确认整段售罄的记录不能含有成交")

    @property
    def key(self):
        return (self.store, self.product, self.channel, self.date, self.start)


@dataclass(frozen=True)
class Promotion:
    store: str
    product: str
    channel: str
    start_date: str
    end_date: str
    start_time: str
    end_time: str
    face_value: float
    merchant_funded: bool


@dataclass(frozen=True)
class Dataset:
    buckets: Tuple[Bucket, ...]
    promotions: Tuple[Promotion, ...]

    def __post_init__(self):
        object.__setattr__(self, "buckets", tuple(self.buckets))
        object.__setattr__(self, "promotions", tuple(self.promotions))
        if len({row.key for row in self.buckets}) != len(self.buckets):
            raise ValueError("同一门店、商品、渠道、日期、时段有重复明细")


def _spread(total, index, length):
    """Spread integer cups evenly across slots without rounding the weekly total."""
    return ((index + 1) * total) // length - (index * total) // length


def _focus_day(scenario, day, baseline):
    if baseline:
        pairs = ((5, 25),) * 8
        open_slots = 8
    elif scenario == "A":
        pairs = ((5, 25),) * 6 + ((0, 25),) * 2
        open_slots = 6
    elif scenario == "B":
        pairs = ((4, 25), (4, 25), (4, 25), (3, 25), (4, 25), (4, 25), (4, 25), (3, 25))
        open_slots = 8
    elif scenario == "D":
        pairs = ((4, 20), (4, 20), (4, 20), (3, 15), (4, 20), (4, 20), (4, 20), (3, 15))
        open_slots = 8
    else:
        pairs = ((4, 25),) * 7 + ((0, 25),)
        open_slots = 7
    for i, (cups, visits) in enumerate(pairs):
        start = f"{14 + i // 4:02d}:{15 * (i % 4):02d}"
        status = AVAILABLE if i < open_slots else SOLD_OUT
        yield Bucket(STORE, PRODUCT, "外卖", day, start, cups, visits, status)


def _other_rows(product, channel, days, start_hour, end_hour, total):
    per_day = (end_hour - start_hour) * 4
    for day_index, day in enumerate(days):
        for slot in range(per_day):
            index = day_index * per_day + slot
            cups = _spread(total, index, len(days) * per_day)
            start = f"{start_hour + slot // 4:02d}:{15 * (slot % 4):02d}"
            yield Bucket(STORE, product, channel, day, start, cups, 4 + 4 * cups, AVAILABLE)


_SECONDARY_CHANNEL_TOTALS = {
    # Week 0 delivery sums: 185 + 332 + 242 = 759; with focus product 600 => 1,359 / 2,090 (65.02%)
    "桂花乌龙拿铁": ((105, 185), (101, 185)),
    "冰美式": ((188, 332), (187, 331)),
    "燕麦拿铁": ((138, 242), (139, 244)),
}


def build_dataset(scenario="A"):
    """Construct two weeks of raw local records. T2 masks A's recent availability log."""
    if scenario == "T2":
        return remove_coverage(build_dataset("A"))
    if scenario not in ("A", "B", "C", "D"):
        raise ValueError("情境必须为 A、B、C、D 或 T2")

    buckets = []
    for week, period in enumerate((PERIOD_A, PERIOD_B)):
        monday = _date(period[0])
        days = [(monday + timedelta(days=i)).isoformat() for i in range(5)]
        for day in days:
            buckets.extend(_focus_day(scenario, day, baseline=(week == 0)))

        # The focus product has a specified breakdown for all other trading hours.
        for channel, first, last, totals in (
            ("堂食", 10, 20, (300, 298)),
            ("外卖", 10, 14, (260, 258)),
            ("外卖", 16, 20, (140, 142)),
        ):
            buckets.extend(_other_rows(PRODUCT, channel, days, first, last, totals[week]))

        for product, week_splits in _SECONDARY_CHANNEL_TOTALS.items():
            dine_in_total, delivery_total = week_splits[week]
            for channel, total in (("堂食", dine_in_total), ("外卖", delivery_total)):
                buckets.extend(_other_rows(product, channel, days, 10, 20, total))

    promotions = () if scenario == "D" else (Promotion(STORE, PRODUCT, "外卖", *PERIOD_A, *AFTERNOON, 2, True),)
    return Dataset(tuple(sorted(buckets, key=lambda row: row.key)), promotions)


def edit_bucket(dataset, *, date, start, store=STORE, product=PRODUCT, channel="外卖",
                cups: Optional[int] = None, visits: Optional[int] = None,
                availability: Optional[str] = None):
    """Return an edited snapshot; the named bucket must already exist."""
    key = (store, product, channel, date, start)
    updates = {k: v for k, v in (("cups", cups), ("visits", visits),
                                  ("availability", availability)) if v is not None}
    rows = list(dataset.buckets)
    for i, row in enumerate(rows):
        if row.key == key:
            rows[i] = replace(row, **updates)
            return Dataset(tuple(rows), dataset.promotions)
    raise KeyError(key)


def remove_coverage(dataset, *, store=STORE, product=PRODUCT, channel="外卖",
                    period=PERIOD_B, time_window=AFTERNOON):
    """Mask only the coverage evidence; sales and visits keep their original values."""
    first, last = period
    start, end = time_window
    if _date(first) > _date(last):
        raise ValueError("起始日期须早于或等于结束日期")
    _quarter_hour(start)
    _quarter_hour(end)
    if start >= end:
        raise ValueError("起始时间须早于结束时间")
    rows = []
    matched = False
    for row in dataset.buckets:
        if ((row.store, row.product, row.channel) == (store, product, channel)
                and first <= row.date <= last and start <= row.start < end):
            matched = True
            row = replace(row, availability=UNKNOWN)
        rows.append(row)
    if not matched:
        raise ValueError("范围内没有匹配的明细")
    return Dataset(tuple(rows), dataset.promotions)


def diff_snapshots(before, after):
    """Compare by business key, reporting exact changed fields in deterministic order."""
    old = {row.key: row for row in before.buckets}
    new = {row.key: row for row in after.buckets}
    changes = []
    for key in sorted(old.keys() | new.keys()):
        left, right = old.get(key), new.get(key)
        if left == right:
            continue
        fields = [name for name in ("cups", "visits", "availability")
                  if left is None or right is None or getattr(left, name) != getattr(right, name)]
        changes.append({
            "key": dict(zip(("store", "product", "channel", "date", "start"), key)),
            "before": {k: getattr(left, k) for k in fields} if left else None,
            "after": {k: getattr(right, k) for k in fields} if right else None,
        })
    return {
        "buckets": changes,
        "promotions": {
            "removed": [asdict(p) for p in before.promotions if p not in after.promotions],
            "added": [asdict(p) for p in after.promotions if p not in before.promotions],
        },
    }
