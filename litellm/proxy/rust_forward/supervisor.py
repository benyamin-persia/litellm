import asyncio
import contextlib
import os
import shutil
import signal
import socket
import sys
import sysconfig
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum
from functools import partial
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import TypeAdapter
from typing_extensions import assert_never

from litellm.constants import GRACEFUL_SHUTDOWN_TEARDOWN_HEADROOM_SECONDS
from litellm.proxy.rust_forward.mode import RUST_HOP, supervised_environment
from litellm.proxy.rust_forward.server import Listener, PythonServer, Server
from litellm.rust_bridge.configuration import ENV_NAME

_ADDRESS: Final = TypeAdapter(tuple[str, int])
PROBE_INTERVAL_SECONDS: Final = 0.05


def gateway_binary(scripts_dir: str) -> str | None:
    name: Final = "litellm-gateway.exe" if os.name == "nt" else "litellm-gateway"
    return shutil.which(name, path=scripts_dir)


@dataclass(frozen=True, slots=True)
class StartupError:
    reason: str


def startup_check(server: PythonServer, binary: str | None) -> str | StartupError:
    if server.server in (Server.HYPERCORN, Server.GRANIAN):
        return StartupError(f"{ENV_NAME} does not support {server.server.value}")
    if server.listener is not Listener.TCP:
        return StartupError(f"{ENV_NAME} does not support {server.listener.value} on the public port")
    if os.name != "posix":
        return StartupError(f"{ENV_NAME} requires POSIX inherited sockets and process signals")
    if binary is None:
        return StartupError(
            f"{ENV_NAME} requires the litellm-gateway binary. Install litellm[proxy] in this environment"
        )
    return binary


class Child(Enum):
    RUST = "rust"
    PYTHON = "python"


# Both stop at once, as Python alone did. Python ends its long streams within its graceful timeout, which Rust's drain
# already covers, so stopping Python only after Rust exits would hold Python's shutdown, spend flush included, behind
# streams only Python can end. Rust goes first so it stops accepting before Python does.
SHUTDOWN_ORDER: Final = (Child.RUST, Child.PYTHON)


class ExitCode(IntEnum):
    CLEAN = 0
    CHILD_FAILED = 1


@dataclass(frozen=True, slots=True)
class Stop:
    signum: signal.Signals


@dataclass(frozen=True, slots=True)
class Exited:
    child: Child
    code: int


@dataclass(frozen=True, slots=True)
class Listening:
    pass


# Python alone takes no connections until it has booted, so Rust only opens the public port once Python listens.
@dataclass(frozen=True, slots=True)
class Starting:
    pass


@dataclass(frozen=True, slots=True)
class Running:
    pass


@dataclass(frozen=True, slots=True)
class Draining:
    running: frozenset[Child]


@dataclass(frozen=True, slots=True)
class Finished:
    code: ExitCode


@dataclass(frozen=True, slots=True)
class Signal:
    child: Child
    signum: signal.Signals


Event: TypeAlias = Stop | Exited | Listening
State: TypeAlias = Starting | Running | Draining | Finished


def step(state: State, event: Event) -> tuple[State, tuple[Signal, ...]]:
    match state:
        case Starting():
            match event:
                case Listening():
                    return Running(), ()
                case Stop(signum):
                    return Draining(frozenset({Child.PYTHON})), (Signal(Child.PYTHON, signum),)
                case Exited():
                    return Finished(ExitCode.CHILD_FAILED), ()
                case _:
                    assert_never(event)
        case Running():
            match event:
                case Stop(signum):
                    return Draining(frozenset(SHUTDOWN_ORDER)), tuple(Signal(child, signum) for child in SHUTDOWN_ORDER)
                case Exited():
                    return Finished(ExitCode.CHILD_FAILED), ()
                case Listening():
                    return state, ()
                case _:
                    assert_never(event)
        case Draining(running):
            match event:
                case Stop() | Listening():
                    return state, ()
                case Exited(child, code) if child in running and code == 0:
                    remaining: Final = running - {child}
                    return (Draining(remaining) if remaining else Finished(ExitCode.CLEAN)), ()
                case Exited():
                    return Finished(ExitCode.CHILD_FAILED), ()
                case _:
                    assert_never(event)
        case Finished():
            return state, ()
        case _:
            assert_never(state)


@dataclass(frozen=True, slots=True)
class ChildSpec:
    argv: tuple[str, ...]
    env: Mapping[str, str]
    pass_fds: tuple[int, ...]


def python_spec(
    command: Sequence[str], listener_fd: int, upstream_port: int, server: PythonServer, environ: Mapping[str, str]
) -> ChildSpec:
    return ChildSpec(
        argv=(*command, "--port", str(upstream_port)),
        env=MappingProxyType(
            {**environ, **supervised_environment(listener_fd, server.proxy_headers, server.trusted_proxies)}
        ),
        pass_fds=(listener_fd,),
    )


def rust_spec(binary: str, upstream_port: int, server: PythonServer, environ: Mapping[str, str]) -> ChildSpec:
    return ChildSpec(
        argv=(binary,),
        env=MappingProxyType(
            {
                **environ,
                "LITELLM_FORWARD_UPSTREAM": f"http://{RUST_HOP}:{upstream_port}",
                "LITELLM_FORWARD_HOST": server.host,
                "LITELLM_FORWARD_PORT": str(server.port),
                "LITELLM_FORWARD_UPSTREAM_KEEPALIVE": str(server.keepalive_seconds),
                "LITELLM_FORWARD_SHUTDOWN_DRAIN": str(
                    server.graceful_timeout_seconds + GRACEFUL_SHUTDOWN_TEARDOWN_HEADROOM_SECONDS
                ),
            }
        ),
        pass_fds=(),
    )


def private_socket() -> socket.socket:
    private: Final = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    private.bind((RUST_HOP, 0))
    return private


async def _spawn(spec: ChildSpec) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        *spec.argv, env=dict(spec.env), pass_fds=spec.pass_fds, start_new_session=True
    )


def _terminate_group(process: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)


async def _report_exit(child: Child, process: asyncio.subprocess.Process, events: asyncio.Queue[Event]) -> None:
    events.put_nowait(Exited(child, await process.wait()))


async def _accepts(port: int) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(RUST_HOP, port), PROBE_INTERVAL_SECONDS)
    except (OSError, asyncio.TimeoutError):
        return False
    writer.close()
    return True


async def _report_listening(port: int, events: asyncio.Queue[Event]) -> None:
    while not await _accepts(port):
        await asyncio.sleep(PROBE_INTERVAL_SECONDS)
    events.put_nowait(Listening())


@contextlib.asynccontextmanager
async def _running(
    child: Child, process: asyncio.subprocess.Process, events: asyncio.Queue[Event]
) -> AsyncGenerator[None]:
    waiter: Final = asyncio.create_task(_report_exit(child, process, events))
    try:
        yield
    finally:
        _terminate_group(process)
        await waiter


@contextlib.asynccontextmanager
async def _in_background(work: Coroutine[None, None, None]) -> AsyncGenerator[None]:
    task: Final = asyncio.create_task(work)
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _drive(
    state: State,
    events: asyncio.Queue[Event],
    children: Mapping[Child, asyncio.subprocess.Process],
    start_rust: Callable[[], Awaitable[asyncio.subprocess.Process]],
) -> ExitCode:
    if isinstance(state, Finished):
        return state.code
    following, signals = step(state, await events.get())
    for sent in signals:
        with contextlib.suppress(ProcessLookupError):
            children[sent.child].send_signal(sent.signum)
    if not (isinstance(state, Starting) and isinstance(following, Running)):
        return await _drive(following, events, children, start_rust)
    rust: Final = await start_rust()
    async with _running(Child.RUST, rust, events):
        return await _drive(following, events, MappingProxyType({**children, Child.RUST: rust}), start_rust)


async def _supervise(binary: str, command: Sequence[str], server: PythonServer, environ: Mapping[str, str]) -> ExitCode:
    loop: Final = asyncio.get_running_loop()
    events: Final[asyncio.Queue[Event]] = asyncio.Queue()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, events.put_nowait, Stop(signum))
    with private_socket() as private:
        _, upstream_port = _ADDRESS.validate_python(private.getsockname())
        python: Final = await _spawn(python_spec(command, private.fileno(), upstream_port, server, environ))
    async with _running(Child.PYTHON, python, events), _in_background(_report_listening(upstream_port, events)):
        return await _drive(
            Starting(),
            events,
            MappingProxyType({Child.PYTHON: python}),
            partial(_spawn, rust_spec(binary, upstream_port, server, environ)),
        )


def _nothing_to_prepare() -> None:
    pass


def supervise(
    server: PythonServer,
    command: Sequence[str],
    environ: Mapping[str, str],
    before_start: Callable[[], None] = _nothing_to_prepare,
    scripts_dir: str = sysconfig.get_path("scripts"),
) -> int:
    """Serve ``server``'s public port from Rust and run ``command`` behind it, or say why that cannot start.

    ``before_start`` runs only once forwarding is known to be possible, so a refused start leaves nothing behind.
    """
    checked: Final = startup_check(server, gateway_binary(scripts_dir))
    if isinstance(checked, StartupError):
        sys.stderr.write(f"{checked.reason}\n")
        return ExitCode.CHILD_FAILED
    before_start()
    try:
        return asyncio.run(_supervise(checked, command, server, environ))
    except OSError as error:
        sys.stderr.write(f"Rust gateway startup failed: {error}\n")
        return ExitCode.CHILD_FAILED
