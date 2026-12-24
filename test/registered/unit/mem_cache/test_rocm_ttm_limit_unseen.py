import builtins
import io

from sglang.srt.mem_cache.pool_host import rocm_budget


def _fake_open(text):
    real = builtins.open

    def fake(path, *args, **kwargs):
        if str(path) == "/sys/module/ttm/parameters/pages_limit":
            return io.StringIO(text)
        return real(path, *args, **kwargs)

    return fake


def test_a_zero_ttm_limit_is_not_a_budget(monkeypatch):
    monkeypatch.setattr(rocm_budget, "is_gfx95_supported", lambda: True)
    monkeypatch.setattr(rocm_budget.base, "ranks_per_host", lambda: 1)
    monkeypatch.setattr(builtins, "open", _fake_open("0\n"))
    assert rocm_budget.rocm_pinnable_share_bytes() is None
    assert rocm_budget.clamp_plain_budget(100 << 30) == 100 << 30


def test_a_visible_ttm_limit_still_clamps(monkeypatch):
    monkeypatch.setattr(rocm_budget, "is_gfx95_supported", lambda: True)
    monkeypatch.setattr(rocm_budget.base, "ranks_per_host", lambda: 1)
    pages = (64 << 30) // rocm_budget.resource.getpagesize()
    monkeypatch.setattr(builtins, "open", _fake_open(f"{pages}\n"))
    assert rocm_budget.rocm_pinnable_share_bytes() == (60 << 30)
    assert rocm_budget.clamp_plain_budget(100 << 30) == 60 << 30
