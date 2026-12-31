from dataclasses import replace

import pytest

from pcf import Context, Segment
from pcf.families.sim import family_a
from pcf.memory_authority import (
    LineageInventory, MemoryAccessDenied, MemoryGrant, RetentionGrant,
    compile_with_authorized_memory, retain_authorized_memory,
)

SUMMARY = Segment("summary", "memory", "derived", provenance="store")
SOURCE = Segment("source", "memory", "original", provenance="store")
INVENTORY = LineageInventory(
    inputs=("summary",),
    required_roots=(("source", SOURCE.hash),),
    parents=(("summary", ("left", "right")), ("left", ("source",)),
             ("right", ("source",)), ("source", ())),
    content_hashes=(("source", SOURCE.hash), ("summary", SUMMARY.hash), ("left", "l"), ("right", "r")),
)


@pytest.mark.parametrize("mode", ["read", "retain"])
def test_independent_inventory(mode):
    args = dict(principal="alice", scope="project", epoch="1", now=10)
    writes = []
    if mode == "read":
        base = MemoryGrant(SOURCE.hash, "alice", "project", "1", "store", 1, 100, False)
    else:
        base = RetentionGrant(SOURCE.hash, "alice", "project", "1", "archive", 1, 100, 80, False)
    grants = {
        "source": base, "other": base,
        "left": replace(base, segment_hash="l", sources=INVENTORY.required_roots),
        "right": replace(base, segment_hash="r", sources=INVENTORY.required_roots),
        "summary": replace(base, segment_hash=SUMMARY.hash, sources=(("left", "l"), ("right", "r"))),
    }

    def check(inventory=INVENTORY, changes=None, inputs=(SUMMARY,)):
        resolve = (grants | (changes or {})).get
        if mode == "read":
            context = Context([Segment("sys", "system", "policy"), *inputs])
            return compile_with_authorized_memory(family_a().compiler, context, **args, max_age=50,
                                                  resolve_grant=resolve, inventory=inventory)
        return retain_authorized_memory(SUMMARY, **args, destination="archive", retain_until=50,
                                        resolve_retention=resolve, sink=writes.append, inventory=inventory)

    check(lambda: INVENTORY)
    assert len(writes) == int(mode == "retain")
    writes.clear()
    summary = grants["summary"]
    for bad in (
        {"summary": replace(summary, sources=(("left", "l"),))},  # same root, missing edge
        {"summary": replace(summary, sources=(("left", "l"),) * 2)},
        {"summary": replace(summary, sources=())},
        {"left": replace(grants["left"], sources=(("other", SOURCE.hash),))},
        {"source": replace(base, revoked=True)},
    ):
        with pytest.raises(MemoryAccessDenied):
            check(changes=bad)
    for inventory in (
        lambda: None, lambda: 1 / 0, {},
        replace(INVENTORY, inputs=("summary", "summary")),
        replace(INVENTORY, required_roots=()),
        replace(INVENTORY, required_roots=(("source", "stale"),)),
        replace(INVENTORY, parents=INVENTORY.parents * 2),
        replace(INVENTORY, parents=INVENTORY.parents[:-1] + (("source", ("left",)),), required_roots=()),
        replace(INVENTORY, content_hashes=INVENTORY.content_hashes[:-1] + (("right", "other"),)),
    ):
        with pytest.raises(MemoryAccessDenied):
            check(inventory)
    if mode == "read":
        for inputs in ((), (SUMMARY, SOURCE)):
            with pytest.raises(MemoryAccessDenied):
                check(inputs=inputs)
    assert not writes
