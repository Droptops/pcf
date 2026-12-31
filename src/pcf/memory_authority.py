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


def _strict_identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _timestamp(value: object) -> bool:
    return type(value) is int and abs(value) <= 2**53 - 1 or type(value) is float and math.isfinite(value)


@dataclass(frozen=True)
class LineageInventory:
    """Trusted independently stored inventory of required roots, exact parents and hashes."""

    inputs: tuple[str, ...]
    required_roots: tuple[tuple[str, str], ...]
    parents: tuple[tuple[str, tuple[str, ...]], ...]
    content_hashes: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _ParsedInventory:
    inputs: tuple[str, ...]
    required_roots: dict[str, str]
    parents: dict[str, tuple[str, ...]]
    content_hashes: dict[str, str]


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


def _parse_pairs(pairs: object, label: str) -> dict[str, str]:
    if not isinstance(pairs, tuple):
        raise MemoryAccessDenied(f"invalid {label}")
    result: dict[str, str] = {}
    for item in pairs:
        if not isinstance(item, tuple) or len(item) != 2:
            raise MemoryAccessDenied(f"invalid {label} entry")
        name, digest = item
        if not _strict_identifier(name) or not _strict_identifier(digest) or name in result:
            raise MemoryAccessDenied(f"invalid, duplicate or ambiguous {label} entry")
        result[name] = digest
    return result


def _parse_inventory(
    inventory: LineageInventory | Callable[[], LineageInventory | None],
) -> _ParsedInventory:
    if callable(inventory):
        try:
            inventory = inventory()
        except Exception as exc:
            raise MemoryAccessDenied("lineage inventory lookup failed") from exc
    if not isinstance(inventory, LineageInventory):
        raise MemoryAccessDenied("invalid lineage inventory")
    if (type(inventory.inputs) is not tuple or not all(map(_strict_identifier, inventory.inputs))
            or len(set(inventory.inputs)) != len(inventory.inputs)):
        raise MemoryAccessDenied("invalid or duplicate inventory inputs")
    required_roots = _parse_pairs(inventory.required_roots, "required roots")
    content_hashes = _parse_pairs(inventory.content_hashes, "content hashes")
    if not isinstance(inventory.parents, tuple):
        raise MemoryAccessDenied("invalid lineage parents")
    parent_map: dict[str, tuple[str, ...]] = {}
    for item in inventory.parents:
        if not isinstance(item, tuple) or len(item) != 2:
            raise MemoryAccessDenied("invalid lineage parent entry")
        child, parent_ids = item
        if not _strict_identifier(child) or child in parent_map or not isinstance(parent_ids, tuple):
            raise MemoryAccessDenied("invalid, duplicate or ambiguous lineage parent entry")
        seen_parents: set[str] = set()
        for parent in parent_ids:
            if not _strict_identifier(parent) or parent in seen_parents:
                raise MemoryAccessDenied("invalid, duplicate or ambiguous parent reference")
            seen_parents.add(parent)
        parent_map[child] = parent_ids
    if set(parent_map) != set(content_hashes):
        raise MemoryAccessDenied("incomplete or extra lineage inventory records")
    for parent_ids in parent_map.values():
        for parent in parent_ids:
            if parent not in parent_map:
                raise MemoryAccessDenied("unknown parent in lineage inventory")
    inventory_roots = {node for node, parent_ids in parent_map.items() if not parent_ids}
    if set(required_roots) != inventory_roots:
        raise MemoryAccessDenied("required roots do not match inventory roots")
    for root_id, root_hash in required_roots.items():
        if content_hashes[root_id] != root_hash:
            raise MemoryAccessDenied("stale or conflicting root hash in lineage inventory")
    heights: dict[str, int] = {}
    visiting: set[str] = set()

    def height(node: str) -> int:
        if node in visiting or len(visiting) >= 32:
            raise MemoryAccessDenied("circular or over-deep lineage inventory")
        if node in heights:
            return heights[node]
        visiting.add(node)
        depth = 0 if not parent_map[node] else 1 + max(height(parent) for parent in parent_map[node])
        visiting.remove(node)
        if depth >= 32:
            raise MemoryAccessDenied("circular or over-deep lineage inventory")
        heights[node] = depth
        return depth

    for node in parent_map:
        height(node)
    return _ParsedInventory(inventory.inputs, required_roots, parent_map, content_hashes)


def _verify_inventory(inputs: list[Segment], checked: dict[str, _Grant], inventory: _ParsedInventory) -> None:
    if tuple(item.id for item in inputs) != inventory.inputs:
        raise MemoryAccessDenied("materialized memory differs from inventory")
    if set(checked) != set(inventory.parents):
        raise MemoryAccessDenied("incomplete or extra memory lineage")
    verified_roots: dict[str, str] = {}
    for name, grant in checked.items():
        if grant.segment_hash != inventory.content_hashes[name]:
            raise MemoryAccessDenied("stale or mismatched memory content hash")
        expected_sources = {(parent, inventory.content_hashes[parent]) for parent in inventory.parents[name]}
        if len(grant.sources) != len(expected_sources) or set(grant.sources) != expected_sources:
            raise MemoryAccessDenied("incomplete, substituted or extra memory parents")
        if not grant.sources:
            verified_roots[name] = grant.segment_hash
    if verified_roots != inventory.required_roots:
        raise MemoryAccessDenied("incomplete, substituted or extra required roots")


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
    inventory: LineageInventory | Callable[[], LineageInventory | None] | None = None,
) -> CompiledPrompt:
    """Recheck every memory and its lineage before compilation, including cache hits.

    The host must label memory as such and supply its complete lineage independently
    of the data. Pass an optional trusted ``LineageInventory`` (or zero-argument
    snapshot loader) to cross-check required roots, exact parent relationships and
    content hashes without bypassing grant, provenance or authority checks. This
    cannot identify copied facts omitted from both memory segments and the inventory
    or living in unlabelled history, documents or provider caches. No grant or
    inventory is cached between invocations.
    """
    if (not all(map(_identifier, (principal, scope, epoch))) or not _timestamp(now)
            or not _timestamp(max_age) or max_age < 0):
        raise MemoryAccessDenied("invalid trusted session")
    parsed_inventory = _parse_inventory(inventory) if inventory is not None else None
    memories = [s for s in context.segments if s.kind == "memory"]
    checked = _verified_lineage(
        memories, resolve_grant, MemoryGrant, principal, scope, epoch, now,
        lambda g: _identifier(g.provenance) and now - g.issued_at <= max_age,
    )
    for segment in memories:
        if segment.authority != "data" or checked[segment.id].provenance != segment.provenance:
            raise MemoryAccessDenied("memory must be data with verified provenance")
    if parsed_inventory is not None:
        _verify_inventory(memories, checked, parsed_inventory)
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
    inventory: LineageInventory | Callable[[], LineageInventory | None] | None = None,
) -> object:
    """Validate independent retention grants for the output and every source, then write once.

    The host supplies trusted, complete derivation records and a consistent policy
    snapshot. Pass an optional trusted ``LineageInventory`` (or zero-argument
    snapshot loader) to cross-check required roots, exact parent relationships and
    content hashes without bypassing retention grant checks. The sink must atomically
    persist the payload and its direct sources, enforce the deadline, and coordinate
    revocation/policy changes with this call. This function cannot detect unlabelled
    source material omitted from both grants and the inventory.
    """
    if (not isinstance(segment, Segment) or segment.kind != "memory" or segment.authority != "data"
            or not _identifier(segment.provenance)
            or not all(map(_identifier, (principal, scope, epoch, destination)))
            or not _timestamp(now) or not _timestamp(retain_until) or retain_until <= now
            or not callable(resolve_retention) or not callable(sink)):
        raise MemoryAccessDenied("invalid retention request")
    parsed_inventory = _parse_inventory(inventory) if inventory is not None else None
    checked = _verified_lineage(
        [segment], resolve_retention, RetentionGrant, principal, scope, epoch, now,
        lambda g: g.destination == destination and _timestamp(g.retain_until) and retain_until <= g.retain_until,
    )
    if parsed_inventory is not None:
        _verify_inventory([segment], checked, parsed_inventory)
    grant = checked[segment.id]
    roots = {(name, g.segment_hash) for name, g in checked.items() if not g.sources}
    record = RetainedMemory(segment, destination, retain_until, grant.sources, tuple(sorted(roots)))
    return sink(record)
