"""KDA CP bookkeeping: contiguous slice layouts and the interleave transport plan."""

import unittest

import torch

from sglang.srt.layers.attention.linear.kda_cp_handoff import (
    build_layouts,
    build_transport_plan,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CASES = [(16384, 8), (7, 2), (1001, 8), (13, 4), (9, 8), (356, 8)]


def _valid(total, size):
    return [total // size + (r < total % size) for r in range(size)]


class TestTransportPlan(unittest.TestCase):
    def test_round_trip(self):
        for total, size in CASES:
            with self.subTest(total=total, size=size):
                valid = _valid(total, size)
                tokens = torch.arange(total)
                local = [tokens[r::size] for r in range(size)]
                plans = [
                    build_transport_plan(total, size, r, valid, max(valid), "cpu")
                    for r in range(size)
                ]
                sends = [
                    list(torch.split(local[r], plans[r].send_splits))
                    for r in range(size)
                ]
                contig = []
                for s in range(size):
                    recv = torch.cat([sends[r][s] for r in range(size)])
                    out = torch.empty(plans[s].n_contig, dtype=torch.long)
                    contig.append(out.index_copy_(0, plans[s].recv_pos, recv))
                self.assertTrue(torch.equal(torch.cat(contig), tokens))
                back = [
                    list(
                        torch.split(
                            contig[s].index_select(0, plans[s].recv_pos),
                            plans[s].recv_splits,
                        )
                    )
                    for s in range(size)
                ]
                for r in range(size):
                    got = torch.cat([back[s][r] for s in range(size)])
                    self.assertTrue(torch.equal(got, local[r]))


class TestHaloTransport(unittest.TestCase):
    def test_inbound_carries_the_window(self):
        halo = 3
        for total, size in CASES:
            with self.subTest(total=total, size=size):
                valid = _valid(total, size)
                tokens = torch.arange(total)
                local = [tokens[r::size] for r in range(size)]
                plans = [
                    build_transport_plan(
                        total, size, r, valid, max(valid), "cpu", halo=halo
                    )
                    for r in range(size)
                ]
                sends = [
                    list(
                        torch.split(
                            local[r].index_select(0, plans[r].in_send_index),
                            plans[r].in_send_splits,
                        )
                    )
                    for r in range(size)
                ]
                n = -(-total // size)
                for s in range(size):
                    recv = torch.cat([sends[r][s] for r in range(size)])
                    p = plans[s]
                    out = torch.empty(p.halo + p.n_contig, dtype=torch.long)
                    out.index_copy_(0, p.in_recv_pos, recv)
                    lo, hi = s * n, min((s + 1) * n, total)
                    want = (
                        tokens[max(0, lo - halo) : hi] if hi > lo else tokens[0:0]
                    )
                    self.assertTrue(torch.equal(out, want), (s, out, want))


class TestLayouts(unittest.TestCase):
    def test_pieces_cover_every_token_once(self):
        for lens, size in [([16384], 8), ([100, 2, 3000, 1, 900, 4096], 8), ([5], 8)]:
            with self.subTest(lens=lens, size=size):
                layouts = build_layouts(lens, size)
                seen = []
                for lay in layouts:
                    for p in lay.pieces:
                        self.assertLessEqual(p.hi, lay.n_local)
                        seen += [(p.req, p.g_lo + i) for i in range(p.hi - p.lo)]
                        self.assertEqual(p.starts_req, p.g_lo == lay.req_g0[p.req])
                self.assertEqual(len(seen), sum(lens))
                self.assertEqual(len(set(seen)), sum(lens))

    def test_one_through_piece_per_rank(self):
        # Only a rank's first piece can continue a request from the left.
        lay = build_layouts([10000, 30, 9000], 4)
        for r in lay:
            for p in r.pieces[1:]:
                self.assertTrue(p.starts_req)


if __name__ == "__main__":
    unittest.main()
