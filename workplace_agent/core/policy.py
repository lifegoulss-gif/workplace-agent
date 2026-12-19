"""Policy engine: the written policies, encoded as rules.

The retrieval layer lets the agent *explain* a policy with citations. This
module *enforces* it. Every rule cites the policy clause it implements, so
any decision the agent makes can be traced to the paragraph behind it.

Findings have a severity:
  block     the request cannot go ahead as asked
  approval  it can, after the listed approvers sign off
  info      the requester should know (e.g. a cheaper class applies)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .directory import (
    CITY_HOTEL_RATE,
    FLIGHTS,
    IT_CATEGORIES,
    PREFERRED_IT_SUPPLIERS,
    PROHIBITED,
    Employee,
    Room,
)

HOTEL_CAPS = {"dubai": 900, "abu dhabi": 800, "london": 1100, "singapore": 1000, "shanghai": 850, "beijing": 850}
DEFAULT_HOTEL_CAP = 700


@dataclass
class Finding:
    rule: str
    severity: str  # block | approval | info
    message: str
    citation: str  # chunk id, e.g. "travel_policy#3"
    approvers: list[str] = field(default_factory=list)  # roles: manager, finance, director, it


@dataclass
class Decision:
    findings: list[Finding]

    @property
    def blocked(self) -> bool:
        return any(f.severity == "block" for f in self.findings)

    @property
    def approvers(self) -> list[str]:
        order = ["manager", "it", "finance", "director"]
        needed = {a for f in self.findings for a in f.approvers}
        return [a for a in order if a in needed]

    @property
    def citations(self) -> list[str]:
        return sorted({f.citation for f in self.findings})


# ---------------------------------------------------------------- travel -----
def allowed_cabin(emp: Employee, hours: float) -> str:
    if emp.level >= 8 or hours > 6:
        return "business"
    if 4 <= hours <= 6:
        return "premium_economy"
    return "economy"


CABIN_RANK = {"economy": 0, "premium_economy": 1, "business": 2}


def check_trip(emp: Employee, city: str, days_until: int, nights: int, cabin: str,
               hotel_rate: float | None = None) -> tuple[Decision, dict]:
    f: list[Finding] = []
    city = city.lower()
    hours, *prices = FLIGHTS.get(city, (5.0, 2000, 3500, 8000))
    allowed = allowed_cabin(emp, hours)
    if CABIN_RANK[cabin] > CABIN_RANK[allowed]:
        f.append(Finding("cabin_class", "block",
                         f"{cabin.replace('_', ' ')} isn't allowed for a {hours:.1f}h flight at L{emp.level}; "
                         f"{allowed.replace('_', ' ')} is the maximum", "travel_policy#3"))
        cabin = allowed
    elif CABIN_RANK[cabin] < CABIN_RANK[allowed]:
        f.append(Finding("cabin_class", "info", f"you're entitled to {allowed.replace('_', ' ')} on this route",
                         "travel_policy#3"))
    if days_until < 14:
        f.append(Finding("booking_window", "approval",
                         f"departure is in {days_until} days (< 14): needs a business justification and manager "
                         f"approval", "travel_policy#2", ["manager"]))
    cap = HOTEL_CAPS.get(city, DEFAULT_HOTEL_CAP)
    rate = hotel_rate if hotel_rate is not None else CITY_HOTEL_RATE.get(city, cap)
    if rate > cap:
        f.append(Finding("hotel_cap", "approval", f"hotel {rate} AED/night is above the {city.title()} cap of {cap}",
                         "travel_policy#4", ["director"]))
    international = city not in ("dubai", "abu dhabi")
    flight = prices[CABIN_RANK[cabin]] if international else 0
    per_diem = (250 if international else 150) * nights
    total = flight + rate * nights + per_diem
    if international:
        f.append(Finding("international", "approval", "international trips need line-manager approval",
                         "travel_policy#5", ["manager"]))
    if total > 15_000:
        f.append(Finding("trip_cost", "approval", f"estimated total {total:,.0f} AED is above 15,000",
                         "travel_policy#5", ["director"]))
    quote = {"city": city.title(), "cabin": cabin, "flight_hours": hours, "flight_aed": flight, "hotel_rate": rate,
             "nights": nights, "per_diem_aed": per_diem, "total_aed": total}
    return Decision(f), quote


# ----------------------------------------------------------- procurement -----
def check_purchase(emp: Employee, item: str, quantity: int, unit_price: float, supplier: str | None,
                   cost_centre: str | None, recent_same_supplier_total: float = 0.0,
                   quotes_attached: int = 0) -> tuple[Decision, dict]:
    f: list[Finding] = []
    total = quantity * unit_price
    item_l = item.lower()
    if any(p in item_l for p in PROHIBITED):
        f.append(Finding("prohibited_item", "block", f"'{item}' can't be bought with company funds",
                         "procurement_policy#7"))
    cc = cost_centre or emp.default_cost_centre
    if cc not in emp.cost_centres:
        f.append(Finding("cost_centre", "block", f"you don't have access to cost centre {cc}",
                         "procurement_policy#6"))
    is_it = any(c in item_l for c in IT_CATEGORIES)
    if is_it and supplier and supplier.lower() not in PREFERRED_IT_SUPPLIERS:
        f.append(Finding("preferred_supplier", "approval", f"{supplier.title()} isn't on the preferred IT supplier list",
                         "procurement_policy#4", ["it"]))
    if is_it:
        f.append(Finding("it_additional", "approval", "additional IT equipment needs line-manager approval",
                         "it_policy#2", ["manager"]))
    if total > 1_000:
        f.append(Finding("threshold_manager", "approval", "over 1,000 AED needs line-manager approval",
                         "procurement_policy#2", ["manager"]))
    if total > 10_000:
        f.append(Finding("threshold_finance", "approval", "over 10,000 AED also needs finance approval",
                         "procurement_policy#2", ["finance"]))
        if quotes_attached < 3:
            f.append(Finding("quotes", "approval", "over 10,000 AED needs three competitive quotes "
                                                   f"({quotes_attached} attached)", "procurement_policy#3"))
    if total > 50_000:
        f.append(Finding("threshold_director", "approval", "over 50,000 AED needs director approval and a tender",
                         "procurement_policy#2", ["director"]))
    if recent_same_supplier_total and total <= 10_000 < total + recent_same_supplier_total:
        f.append(Finding("split_purchase", "block",
                         f"this order plus {recent_same_supplier_total:,.0f} AED ordered from the same supplier this "
                         f"week crosses the 10,000 AED threshold: raise one combined request instead",
                         "procurement_policy#5"))
    return Decision(f), {"item": item, "quantity": quantity, "unit_price": unit_price, "total_aed": total,
                         "supplier": supplier, "cost_centre": cc}


# ------------------------------------------------------------- workplace -----
def check_room(room: Room, attendees: int, hours: float, days_ahead: float) -> Decision:
    f: list[Finding] = []
    if room.capacity < attendees:
        f.append(Finding("room_capacity", "block", f"{room.name} seats {room.capacity}, you need {attendees}",
                         "workplace_policy#1"))
    if room.capacity > 2 * attendees:
        f.append(Finding("room_oversize", "block", f"{room.name} ({room.capacity}) is more than double "
                                                    f"{attendees} attendees", "workplace_policy#1"))
    if hours > 4:
        f.append(Finding("room_duration", "block", "bookings are limited to 4 hours", "workplace_policy#1"))
    if days_ahead > 30:
        f.append(Finding("room_window", "block", "rooms can be booked at most 30 days ahead", "workplace_policy#1"))
    if room.board and days_ahead < 1:
        f.append(Finding("board_notice", "block", "board rooms need 24 hours' notice", "workplace_policy#3"))
    return Decision(f)
