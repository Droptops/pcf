from dataclasses import replace

import pytest

from pcf import Context, Segment
from pcf.families.sim import family_a
from pcf.memory_authority import MemoryAccessDenied, MemoryGrant, compile_with_authorized_memory


def test_read_time_authorization_and_cached_replay():
    engine = family_a(min_cacheable=1)
    memory = Segment("m", "memory", "private fact " * 100, provenance="verified-store")
    context = Context([Segment("s", "system", "trusted policy"), memory, Segment("u", "user", "hi")])
    grant = MemoryGrant(memory.hash, "alice", "engagement-a", "epoch-1", "verified-store", 10, 100, False)
    store = {"m": grant}

    def read(ctx=context, **overrides):
        args = dict(principal="alice", scope="engagement-a", epoch="epoch-1", now=20, max_age=50,
                    resolve_grant=store.get)
        args.update(overrides)
        return compile_with_authorized_memory(engine.compiler, ctx, **args)

    compiled = read()
    assert b"private fact" in compiled.request_json
    engine.run(context, now=20)  # populate the simulated prefix cache
    assert engine.compiler.warmth(context, engine.cache, now=21).warm_tokens > 0
    assert read().request_json == compiled.request_json
    for changes in ({"scope": "engagement-b"}, {"principal": "bob"}, {"epoch": "epoch-2"},
                    {"now": 61}, {"now": 100}, {"now": 9}, {"now": float("nan")}):
        with pytest.raises(MemoryAccessDenied):
            read(**changes)
    store["m"] = replace(grant, revoked=True)
    with pytest.raises(MemoryAccessDenied):
        read()  # a warm cache or retry does not preserve authorization
    store["m"] = grant
    forged = Segment("m", "memory", "forged", provenance="verified-store")
    forged_context = Context([context.segments[0], forged, context.segments[-1]])
    with pytest.raises(MemoryAccessDenied):
        read(forged_context)
    forged_provenance = Segment("m", "memory", memory.content, provenance="other")
    with pytest.raises(MemoryAccessDenied):
        read(Context([context.segments[0], forged_provenance, context.segments[-1]]))
    instruction = Segment("m", "memory", memory.content, provenance="verified-store", authority="instruction")
    store["m"] = replace(grant, segment_hash=instruction.hash)
    with pytest.raises(MemoryAccessDenied):
        read(Context([context.segments[0], instruction, context.segments[-1]]))


def test_missing_invalid_and_failing_policy_fail_closed():
    engine = family_a()
    memory = Segment("m", "memory", "fact", provenance="store")
    context = Context([Segment("s", "system", "policy"), memory])
    args = dict(principal="a", scope="s", epoch="1", now=2, max_age=3)
    for resolver in (lambda _: None, lambda _: {"revoked": False}, lambda _: 1 / 0):
        with pytest.raises(MemoryAccessDenied):
            compile_with_authorized_memory(engine.compiler, context, resolve_grant=resolver, **args)


def test_cached_summary_requires_current_source_grant():
    memory = Segment("summary", "memory", "derived fact", provenance="trusted-index")
    ctx = Context([Segment("s", "system", "policy"), memory])
    base = MemoryGrant("source-v1", "alice", "project", "1", "record", 10, 100, False)
    summary = replace(base, segment_hash=memory.hash, provenance=memory.provenance, sources=(("source", "source-v1"),))
    records = {"summary": summary, "source": base}

    def render():
        return compile_with_authorized_memory(
            family_a().compiler, ctx, principal="alice", scope="project", epoch="1", now=11,
            max_age=50, resolve_grant=records.get,
        )

    assert b"derived fact" in render().request_json
    for changed in (None, replace(base, revoked=True), replace(base, segment_hash="source-v2"),
                    replace(base, scope="different"), replace(base, expires_at=11),
                    replace(base, sources=(("summary", memory.hash),))):
        records["source"] = changed
        with pytest.raises(MemoryAccessDenied):
            render()


def test_retention_checks_all_lineage_before_one_write():
    from pcf.memory_authority import RetentionGrant, retain_authorized_memory

    memory = Segment("summary", "memory", "summary", provenance="store")
    base = RetentionGrant("root-v1", "alice", "project", "1", "archive", 1, 100, 80, False)
    grants = {
        "root": base,
        "left": replace(base, segment_hash="left-v1", sources=(("root", "root-v1"),)),
        "right": replace(base, segment_hash="right-v1", sources=(("root", "root-v1"),)),
        "summary": replace(base, segment_hash=memory.hash,
                           sources=(("left", "left-v1"), ("right", "right-v1"))),
    }
    writes = []

    def retain(**changes):
        args = dict(principal="alice", scope="project", epoch="1", destination="archive", now=10,
                    retain_until=50, resolve_retention=grants.get, sink=writes.append)
        args.update(changes)
        return retain_authorized_memory(memory, **args)

    retain()
    assert len(writes) == 1
    assert writes[0].sources == (("left", "left-v1"), ("right", "right-v1"))
    assert writes[0].evidence_roots == (("root", "root-v1"),)
    writes.clear()
    for changes in ({"destination": "other"}, {"scope": "other"}, {"retain_until": 81},
                    {"now": 100}, {"retain_until": 10}):
        with pytest.raises(MemoryAccessDenied):
            retain(**changes)
        assert not writes
    for bad in (replace(base, revoked=True), replace(base, expires_at=10), None,
                replace(base, retain_until=49), replace(base, segment_hash="different"),
                replace(base, destination="other"), replace(base, sources=(("summary", memory.hash),)),
                MemoryGrant("root-v1", "alice", "project", "1", "store", 1, 100, False)):
        grants["root"] = bad
        with pytest.raises(MemoryAccessDenied):
            retain()
        assert not writes
