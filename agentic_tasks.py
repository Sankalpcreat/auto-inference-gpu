"""Workspace-backed SQL repair tasks with separate development and grading fixtures."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Fixture:
    data: str
    expected: tuple


@dataclass(frozen=True)
class Task:
    name: str
    request: str
    schema: str
    broken_query: str
    development: Fixture
    heldout: tuple[Fixture, ...]


TASKS = (
    Task(
        "department-headcount",
        "Fix query.sql to return (department_id, active_count) for every department. Count only active "
        "employees. Departments with zero active employees must still appear. Order by department ID.",
        "CREATE TABLE departments(id INTEGER PRIMARY KEY); "
        "CREATE TABLE employees(id INTEGER PRIMARY KEY, department_id INTEGER, active INTEGER);",
        "SELECT d.id, COUNT(*) FROM departments d JOIN employees e ON e.department_id=d.id "
        "WHERE e.active=1 GROUP BY d.id ORDER BY d.id;",
        Fixture("INSERT INTO departments VALUES (1),(2); "
                "INSERT INTO employees VALUES (10,1,1),(11,2,0);", ((1, 1), (2, 0))),
        (Fixture("INSERT INTO departments VALUES (9),(2),(4); "
                 "INSERT INTO employees VALUES (4,2,0),(5,2,1),(6,2,1),(7,9,NULL);",
                 ((2, 2), (4, 0), (9, 0))),
         Fixture("INSERT INTO departments VALUES (27),(13);", ((13, 0), (27, 0)))),
    ),
    Task(
        "invoice-net",
        "Fix query.sql to return (customer_id, net_cents) for every customer in ID order. "
        "Sum paid invoice amounts and subtract the amounts of refunds belonging to paid invoices. "
        "Unpaid invoices and their refunds must be ignored. Customers without paid invoices owe zero.",
        "CREATE TABLE customers(id INTEGER PRIMARY KEY); "
        "CREATE TABLE invoices(id INTEGER PRIMARY KEY, customer_id INTEGER, amount INTEGER, paid INTEGER); "
        "CREATE TABLE refunds(id INTEGER PRIMARY KEY, invoice_id INTEGER, amount INTEGER);",
        "SELECT i.customer_id, SUM(i.amount)-SUM(r.amount) FROM invoices i JOIN refunds r "
        "ON r.invoice_id=i.id GROUP BY i.customer_id ORDER BY i.customer_id;",
        Fixture("INSERT INTO customers VALUES (1),(2); INSERT INTO invoices VALUES (7,1,900,1); "
                "INSERT INTO refunds VALUES (1,7,100),(2,7,250);", ((1, 550), (2, 0))),
        (Fixture("INSERT INTO customers VALUES (5),(2),(7); "
                 "INSERT INTO invoices VALUES (1,2,925,1),(2,2,110,1),(3,2,1200,0),(4,5,40,0); "
                 "INSERT INTO refunds VALUES (7,1,30),(8,1,10),(9,3,400),(10,4,20);",
                 ((2, 995), (5, 0), (7, 0))),
         Fixture("INSERT INTO customers VALUES (21); INSERT INTO invoices VALUES (1,21,7,1); "
                 "INSERT INTO refunds VALUES (1,1,9);", ((21, -2),))),
    ),
    Task(
        "latest-account-event",
        "Fix query.sql to return (account_id, event_id) for each account with at least one event. "
        "Choose the event with the greatest occurred_at timestamp and break timestamp ties with "
        "the greatest event ID. Order by account ID. Timestamps are non-null integers.",
        "CREATE TABLE events(id INTEGER PRIMARY KEY, account_id INTEGER, occurred_at INTEGER NOT NULL);",
        "SELECT account_id, MAX(id) FROM events GROUP BY account_id ORDER BY account_id;",
        Fixture("INSERT INTO events VALUES (1,10,22),(3,10,21),(4,20,20);", ((10, 1), (20, 4))),
        (Fixture("INSERT INTO events VALUES (2,9,5),(4,9,5),(8,9,4),(15,3,9),(25,3,8);",
                 ((3, 15), (9, 4))),
         Fixture("", ())),
    ),
)

ALLOWED_FUNCTIONS = {"abs", "avg", "coalesce", "count", "ifnull", "max", "min", "nullif", "round",
                     "row_number", "sum", "total"}


def _authorize(action, _first, second, _database, _view):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (second or "").lower() in ALLOWED_FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def observed_rows(task, fixture, query):
    with closing(sqlite3.connect(":memory:")) as database:
        database.executescript(task.schema + fixture.data)
        database.execute("PRAGMA query_only = ON")
        database.set_authorizer(_authorize)
        steps = 0

        def count_steps():
            nonlocal steps
            steps += 1
            return steps > 100

        database.set_progress_handler(count_steps, 1000)
        rows = database.execute(query).fetchmany(len(fixture.expected) + 1)
        return tuple(rows)


class Workspace:
    def __init__(self, folder: Path, task: Task):
        self.task = task
        self.query_file = folder / "query.sql"
        self.query_file.write_text(task.broken_query + "\n")
        self.edited = False

    def tool(self, name, arguments):
        if name == "inspect_query" and not arguments:
            return self.task.schema + "\nquery.sql:\n" + self.query_file.read_text()
        if name == "write_query" and set(arguments) == {"query"}:
            query = arguments["query"]
            if isinstance(query, str) and 0 < len(query) <= 4096:
                self.query_file.write_text(query)
                self.edited = True
                return "query.sql saved."
        if name == "test_query" and not arguments:
            fixture = self.task.development
            try:
                actual = observed_rows(self.task, fixture, self.query_file.read_text())
            except sqlite3.Error as exc:
                return f"query.sql failed: {exc}"
            if actual == fixture.expected:
                return "Development tests passed."
            return f"Expected {fixture.expected!r}, got {actual!r}."
        return "Invalid tool or arguments."

    def grade(self):
        if not self.edited:
            return False
        query = self.query_file.read_text()
        try:
            return all(observed_rows(self.task, fixture, query) == fixture.expected
                       for fixture in self.task.heldout)
        except sqlite3.Error:
            return False
