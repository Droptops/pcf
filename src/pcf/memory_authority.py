"""Authorize typed memory segments, including their sources, at compilation time.

The host supplies a trusted context structure, session, clock and grant resolver.
The resolver must consult a consistent current policy snapshot for this send.
Compiled prompts are single-use snapshots. Do not replay them after a policy change.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from .compiler import CompiledPrompt, ContextCompiler
from .segments import Context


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
    checked: dict[str, MemoryGrant] = {}
    visiting: set[str] = set()

    def verify(name: str, digest: str) -> MemoryGrant:
        if not _identifier(name) or not _identifier(digest) or name in visiting or len(visiting) >= 32:
            raise MemoryAccessDenied("invalid, circular or over-deep memory lineage")
        if name in checked:
            if checked[name].segment_hash != digest:
                raise MemoryAccessDenied("source version conflict")
            return checked[name]
        try:
            grant = resolve_grant(name)
        except Exception as exc:
            raise MemoryAccessDenied("grant lookup failed") from exc
        if (not isinstance(grant, MemoryGrant) or grant.revoked is not False
                or grant.segment_hash != digest or not _identifier(grant.provenance)
                or (grant.principal, grant.scope, grant.epoch) != (principal, scope, epoch)
                or not _timestamp(grant.issued_at) or not _timestamp(grant.expires_at)
                or not grant.issued_at <= now < grant.expires_at or now - grant.issued_at > max_age
                or not isinstance(grant.sources, tuple)):
            raise MemoryAccessDenied("invalid, stale or unauthorized memory grant")
        visiting.add(name)
        for source in grant.sources:
            if not isinstance(source, tuple) or len(source) != 2:
                raise MemoryAccessDenied("invalid memory source")
            verify(*source)
        visiting.remove(name)
        checked[name] = grant
        return grant

    for segment in context.segments:
        if segment.kind == "memory":
            if segment.authority != "data" or verify(segment.id, segment.hash).provenance != segment.provenance:
                raise MemoryAccessDenied("memory must be data with verified provenance")
    return compiler.compile(context)
