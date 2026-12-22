"""Authorize typed memory segments, including their sources, at compilation time.

The host supplies a trusted context structure, session, clock and grant resolver.
The resolver must consult a consistent current policy snapshot for this send.
Compiled prompts are single-use snapshots. Do not replay them after a policy change.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, TypeVar

from .compiler import CompiledPrompt, ContextCompiler
from .segments import Context, Segment


@dataclass(frozen=True)
class MemoryGrant:
    segment_hash: str
    principal: str
    scope: str
    epoch: str
    provenance: str
    issued_at: float
    expires_at: float
    revoked: bool
    # Trusted derivation records pin the specific versions used in a summary.
    sources: tuple[tuple[str, str], ...] = ()


class MemoryAccessDenied(ValueError):
    """No current authorization for one or more inputs."""


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _timestamp(value: object) -> bool:
    return type(value) is int and abs(value) <= 2**53 - 1 or type(value) is float and math.isfinite(value)


@dataclass(frozen=True)
class RetentionGrant:
    """Trusted authorization to retain one version at a destination until a deadline."""

    segment_hash: str
    principal: str
    scope: str
    epoch: str
    destination: str
    issued_at: float
    expires_at: float
    retain_until: float
    revoked: bool
    sources: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class RetainedMemory:
    """Payload and trusted direct lineage to store together for future checks."""

    segment: Segment
    destination: str
    retain_until: float
    sources: tuple[tuple[str, str], ...]
    evidence_roots: tuple[tuple[str, str], ...]


_Grant = TypeVar("_Grant", MemoryGrant, RetentionGrant)


def _verified_lineage(
    inputs: list[Segment], resolve: Callable[[str], _Grant | None], grant_type: type[_Grant],
    principal: str, scope: str, epoch: str, now: float, allowed: Callable[[_Grant], bool],
) -> dict[str, _Grant]:
    """Verify one consistent snapshot, caching shared ancestors only within this request."""
    checked: dict[str, _Grant] = {}
    visiting: set[str] = set()

    def verify(name: str, digest: str) -> None:
        if not _identifier(name) or not _identifier(digest) or name in visiting or len(visiting) >= 32:
            raise MemoryAccessDenied("invalid, circular or over-deep memory lineage")
        if name in checked:
            if checked[name].segment_hash != digest:
                raise MemoryAccessDenied("source version conflict")
            return
        try:
            grant = resolve(name)
        except Exception as exc:
            raise MemoryAccessDenied("grant lookup failed") from exc
        if (not isinstance(grant, grant_type) or grant.revoked is not False or grant.segment_hash != digest
                or (grant.principal, grant.scope, grant.epoch) != (principal, scope, epoch)
                or not _timestamp(grant.issued_at) or not _timestamp(grant.expires_at)
                or not grant.issued_at <= now < grant.expires_at or not allowed(grant)
                or not isinstance(grant.sources, tuple)):
            raise MemoryAccessDenied("invalid, expired or unauthorized grant")
        visiting.add(name)
        for source in grant.sources:
            if not isinstance(source, tuple) or len(source) != 2:
                raise MemoryAccessDenied("invalid memory source")
            verify(*source)
        visiting.remove(name)
        checked[name] = grant

    for segment in inputs:
        verify(segment.id, segment.hash)
    return checked


def compile_with_authorized_memory(
    compiler: ContextCompiler,
    context: Context,
    *,
    principal: str,
    scope: str,
    epoch: str,
    now: float,
    max_age: float,
    resolve_grant: Callable[[str], MemoryGrant | None],
) -> CompiledPrompt:
    """Recheck every memory and its lineage before compilation, including cache hits.

    The host must label memory as such and supply its complete lineage independently
    of the data. This cannot identify copied facts in unlabelled history, documents
    or provider caches. No grant is cached between invocations.
    """
    if (not all(map(_identifier, (principal, scope, epoch))) or not _timestamp(now)
            or not _timestamp(max_age) or max_age < 0):
        raise MemoryAccessDenied("invalid trusted session")
    memories = [s for s in context.segments if s.kind == "memory"]
    checked = _verified_lineage(
        memories, resolve_grant, MemoryGrant, principal, scope, epoch, now,
        lambda g: _identifier(g.provenance) and now - g.issued_at <= max_age,
    )
    for segment in memories:
        if segment.authority != "data" or checked[segment.id].provenance != segment.provenance:
            raise MemoryAccessDenied("memory must be data with verified provenance")
    return compiler.compile(context)


def retain_authorized_memory(
    segment: Segment,
    *,
    principal: str,
    scope: str,
    epoch: str,
    destination: str,
    now: float,
    retain_until: float,
    resolve_retention: Callable[[str], RetentionGrant | None],
    sink: Callable[[RetainedMemory], object],
) -> object:
    """Validate independent retention grants for the output and every source, then write once.

    The host supplies trusted, complete derivation records and a consistent policy
    snapshot. The sink must atomically persist the payload and its direct sources,
    enforce the deadline, and coordinate revocation/policy changes with this call.
    This function cannot detect omitted or unlabelled source material.
    """
    if (not isinstance(segment, Segment) or segment.kind != "memory" or segment.authority != "data"
            or not _identifier(segment.provenance)
            or not all(map(_identifier, (principal, scope, epoch, destination)))
            or not _timestamp(now) or not _timestamp(retain_until) or retain_until <= now
            or not callable(resolve_retention) or not callable(sink)):
        raise MemoryAccessDenied("invalid retention request")
    checked = _verified_lineage(
        [segment], resolve_retention, RetentionGrant, principal, scope, epoch, now,
        lambda g: g.destination == destination and _timestamp(g.retain_until) and retain_until <= g.retain_until,
    )
    grant = checked[segment.id]
    roots = {(name, g.segment_hash) for name, g in checked.items() if not g.sources}
    record = RetainedMemory(segment, destination, retain_until, grant.sources, tuple(sorted(roots)))
    return sink(record)
