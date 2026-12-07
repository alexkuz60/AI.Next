from __future__ import annotations

import numpy as np

from state import FileEntry, LRUCache


def test_lru_cache_evicts_least_recently_used() -> None:
    cache = LRUCache(max_items=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1
    cache.put("c", 3)
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert len(cache) == 2


def test_file_entry_caches_sorted_rows() -> None:
    data = np.array([[2, 1], [4, 3]])
    entry = FileEntry(filename="t.csv", data=data, nums=4, orders=2)

    assert entry.data_for(False) is data
    sorted_rows = entry.data_for(True)
    assert sorted_rows.tolist() == [[1, 2], [3, 4]]
    assert entry.data_for(True) is sorted_rows
    assert data.tolist() == [[2, 1], [4, 3]]
