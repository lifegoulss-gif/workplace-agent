"""Mock enterprise systems: HR directory, room inventory, flight search, supplier list.

In a real deployment each of these is an integration (HRIS, calendar/room
system, travel management company API, procurement ERP). The agent only sees
them through tools, so swapping a mock for a real API doesn't touch the agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Employee:
    id: str
    name: str
    level: int
    department: str
    cost_centres: list[str]
    manager_id: str | None
    roles: set[str] = field(default_factory=set)  # "finance", "director", "it"

    @property
    def default_cost_centre(self) -> str:
        return self.cost_centres[0]


EMPLOYEES: dict[str, Employee] = {e.id: e for e in [
    Employee("E100", "Lina Haddad", 5, "Engineering", ["CC-ENG-01"], "E200"),
    Employee("E101", "Arjun Mehta", 4, "Sales", ["CC-SAL-02"], "E201"),
    Employee("E102", "Grace Liu", 8, "Product", ["CC-PRD-01", "CC-PRD-02"], "E300"),
    Employee("E200", "Omar Saleh", 7, "Engineering", ["CC-ENG-01"], "E300", {"manager"}),
    Employee("E201", "Mona Aziz", 7, "Sales", ["CC-SAL-02"], "E300", {"manager"}),
    Employee("E300", "David Chen", 9, "Operations", ["CC-OPS-01"], None, {"manager", "director"}),
    Employee("F001", "Rami Khoury", 6, "Finance", ["CC-FIN-01"], "E300", {"finance"}),
    Employee("T001", "Sofia Ramos", 6, "IT", ["CC-IT-01"], "E300", {"it"}),
]}


@dataclass(frozen=True)
class Room:
    id: str
    name: str
    building: str
    floor: int
    capacity: int
    vc: bool
    board: bool = False


ROOMS = [
    Room("R-A101", "Palm", "Tower A", 1, 4, False),
    Room("R-A102", "Creek", "Tower A", 1, 6, True),
    Room("R-A201", "Marina", "Tower A", 2, 8, True),
    Room("R-A202", "Dune", "Tower A", 2, 10, False),
    Room("R-B301", "Falcon", "Tower B", 3, 12, True),
    Room("R-B302", "Oasis", "Tower B", 3, 6, True),
    Room("R-B401", "Summit", "Tower B", 4, 20, True, board=True),
]

# route -> (flight hours, economy, premium economy, business) in AED
FLIGHTS: dict[str, tuple[float, int, int, int]] = {
    "london": (7.5, 3200, 5200, 11800),
    "singapore": (7.2, 2900, 4800, 10900),
    "shanghai": (8.4, 3400, 5600, 12600),
    "beijing": (8.0, 3300, 5400, 12100),
    "mumbai": (3.1, 1100, 1900, 3900),
    "cairo": (4.1, 1500, 2600, 5800),
    "riyadh": (2.2, 900, 1500, 3100),
    "abu dhabi": (0.0, 0, 0, 0),  # domestic, ground transport
}
CITY_HOTEL_RATE = {"london": 1050, "singapore": 940, "shanghai": 780, "beijing": 820, "mumbai": 640,
                   "cairo": 560, "riyadh": 690, "abu dhabi": 760, "dubai": 820}

PREFERRED_IT_SUPPLIERS = {"techsource", "gulf it supplies", "dell direct"}
IT_CATEGORIES = {"laptop", "monitor", "keyboard", "mouse", "headset", "dock", "webcam"}
PROHIBITED = {"gift card", "alcohol", "personal"}
