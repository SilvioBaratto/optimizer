"""Contract tests for ``portopt_db.data_job_requests`` and its repository.

A ``runtime_checkable`` ``isinstance`` check only proves the method names exist, so
the conformance test also compares each port method's parameters (names, kinds,
defaults) and resolved type hints with the repository's. The module tests check what
the cockpit relies on: the port imports nothing outside the standard library, and the
value types are one set of objects however they are imported.
"""

from __future__ import annotations

import dataclasses
import inspect
import subprocess
import sys
import typing
from collections.abc import Callable

import pytest
from sqlalchemy.orm import Session

from portopt_db import data_job_requests
from portopt_db.base import Base
from portopt_db.data_job_requests import (
    DataJobRequestPort,
    RequestAlreadyActiveError,
    RequestRecord,
)
from portopt_db.repositories import jobs
from portopt_db.repositories.jobs import data_job_request_repository
from portopt_db.repositories.jobs.data_job_request_repository import (
    DataJobRequestRepository,
)

_PORT_METHODS = {
    "submit",
    "claim_next",
    "heartbeat",
    "finish",
    "get",
    "latest_by_name",
}


def _port_methods(port: type) -> set[str]:
    return {
        name
        for name, member in vars(port).items()
        if inspect.isfunction(member) and not name.startswith("_")
    }


def _parameters(method: Callable[..., object]) -> list[tuple[str, object, object]]:
    return [
        (param.name, param.kind, param.default)
        for param in inspect.signature(method).parameters.values()
    ]


@pytest.mark.criterion("REQ-ING-048")
def test_the_port_declares_the_six_queue_operations() -> None:
    """Validates DataJobRequestPort: the queue's whole surface is the six operations
    its consumers use, so a method added to the repository alone is not part of the
    contract."""
    assert _port_methods(DataJobRequestPort) == _PORT_METHODS


@pytest.mark.criterion("REQ-ING-048")
def test_the_repository_satisfies_the_port(db_session: Session) -> None:
    """Validates DataJobRequestRepository: it is the port's instance, with each
    operation's parameters, keyword-only markers and type hints equal to the port's."""
    assert isinstance(DataJobRequestRepository(db_session), DataJobRequestPort)
    for name in sorted(_PORT_METHODS):
        port_method = getattr(DataJobRequestPort, name)
        concrete = getattr(DataJobRequestRepository, name)
        assert _parameters(concrete) == _parameters(port_method), name
        assert typing.get_type_hints(concrete) == typing.get_type_hints(port_method), (
            name
        )


@pytest.mark.criterion("REQ-ING-048")
def test_the_repository_is_not_a_subclass_of_the_port() -> None:
    """Validates DataJobRequestRepository: it satisfies the port structurally, so a
    signature drift is caught by the conformance test rather than inherited away."""
    assert DataJobRequestPort not in DataJobRequestRepository.__mro__


@pytest.mark.criterion("REQ-ING-048")
def test_the_port_names_no_orm_entity() -> None:
    """Validates DataJobRequestPort: no operation takes or returns an ORM model, and
    the record that crosses it is a frozen dataclass."""
    hints = [
        hint
        for name in _PORT_METHODS
        for hint in typing.get_type_hints(getattr(DataJobRequestPort, name)).values()
    ]
    reachable: list[object] = []
    pending: list[object] = [*hints, *typing.get_type_hints(RequestRecord).values()]
    while pending:
        candidate = pending.pop()
        reachable.append(candidate)
        pending.extend(typing.get_args(candidate))

    assert RequestRecord in reachable
    assert not [
        item for item in reachable if isinstance(item, type) and issubclass(item, Base)
    ]
    assert dataclasses.is_dataclass(RequestRecord)
    assert RequestRecord.__dataclass_params__.frozen


@pytest.mark.criterion("REQ-ING-048")
def test_the_value_types_are_the_same_objects_wherever_they_are_imported() -> None:
    """Validates portopt_db.data_job_requests: the record and the refusal moved out
    of the repository module, and the old import paths still name the same classes."""
    for module in (data_job_request_repository, jobs):
        assert module.RequestRecord is RequestRecord
        assert module.RequestAlreadyActiveError is RequestAlreadyActiveError
    assert data_job_requests.__all__ == [
        "DataJobRequestPort",
        "RequestAlreadyActiveError",
        "RequestRecord",
    ]


@pytest.mark.criterion("REQ-ING-048")
def test_the_port_module_imports_only_the_standard_library() -> None:
    """Validates portopt_db.data_job_requests: importing it loads no module outside
    the standard library and ``portopt_db`` itself, so the cockpit can type against
    the port without SQLAlchemy."""
    probe = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import portopt_db.data_job_requests\n"
        "loaded = {name.split('.')[0] for name in set(sys.modules) - before}\n"
        "print(sorted(loaded - set(sys.stdlib_module_names) - {'portopt_db'}))\n"
    )

    # The interpreter and the probe text are fixed; nothing external reaches argv.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    assert result.stdout.strip() == "[]"
