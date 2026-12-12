from adofai_layout import seat_routes
from adofai_layout.grid import Slot
from scripts.seat_routes_round import policy_from_decisions


def test_replay_uses_current_rule_when_candidates_change() -> None:
    decisions = {
        "1": {
            "tiles": 24,
            "signature": [[3.0, 4.0, 90.0]],
            "choice": 0,
            "backup": -1,
            "reason": "old exit",
        }
    }
    context = {"phrase": 1, "tiles": 24, "signature": [[7.0, 2.0, 0.0]]}
    choice, backup, reason = policy_from_decisions(
        decisions, seat_routes.choose_rule_preview
    )([], context)
    assert (choice, backup) == seat_routes.choose_rule_preview([], context)[:2]
    assert "old exit" not in reason
    assert reason.startswith("[diverged]")


def test_backup_over_far_limit_falls_back_to_plain_beam(monkeypatch) -> None:
    slots = [Slot(180.0)] * 24
    gaps = [100.0] * len(slots)
    real_routes = seat_routes.routes_for_phrase

    def crossing_routes(*args, **kwargs):
        route, = real_routes(*args, **kwargs)
        route.far = 3
        return [route, route]

    monkeypatch.setattr(seat_routes, "routes_for_phrase", crossing_routes)
    _, report = seat_routes.layout_with_routes(
        slots, gaps, policy=lambda routes, context: (0, 1, "model choice"), far_limit=2
    )
    row, = report["log"]
    assert row["choice"] == -1
    assert len(row["rejected"]) == 2


def test_the_frontier_holds_routes_that_trade_off() -> None:
    """A global sort by cost makes the frontier five copies of the cheapest drawing.

    The category pass is what makes "advance further but pay a Twirl" a real
    option instead of a slightly worse copy of the same arc.
    """
    from adofai_layout.skeleton import Occupancy, _State

    def route(end, exit_deg, cost, progress, fresh, crossings, twirls):
        state = _State(
            cost, end[0], end[1], exit_deg, [], 1, 0, crossings, 0, twirls,
            Occupancy(), Occupancy(),
        )
        return seat_routes.Route(
            signs=(1,), points=((0.0, 0.0), end), end=end, start=(0.0, 0.0),
            exit=exit_deg, net_turn=0.0, far=crossings, short=0, tiny=0,
            twirls=twirls, progress=progress, fresh=fresh, returns=False,
            radius_end=math_hypot(end), radius_start=0.0, cost=cost,
            landing_error=abs(math_hypot(end) - 40.0), state=state,
        )

    routes = [
        route((20.0, 0.0), 0.0, 1.0, 20.0, 0.1, 2, 6),
        route((38.0, 0.0), 0.0, 4.0, 38.0, 0.5, 0, 8),
        route((0.0, 40.0), 90.0, 3.0, 10.0, 0.6, 0, 2),
        route((38.0, 2.0), 0.0, 4.5, 37.0, 0.45, 1, 9),  # dominated by the 38 one
    ]
    picked = seat_routes._frontier_pick(routes, 5, 0.0)
    exits = {round(r.exit) for r in picked}
    assert 0.0 in exits and 90.0 in exits, [r.end for r in picked]
    assert routes[3] not in picked, "a worse copy of the same handover should go"
    assert picked[0].cost == 1.0, "index 0 is always what the beam would have done"


def math_hypot(point) -> float:
    import math

    return math.hypot(point[0], point[1])


def test_preview_reports_what_the_next_phrase_can_still_do() -> None:
    from adofai_layout.rhythm import build_with_pause  # noqa: F401  (import guard)

    slots = [Slot(90.0, 0.0, 1.0, "exact")] * 40
    gaps = [90.0 * 1000.0 / (3.0 * 340.0)] * 40
    from adofai_layout.skeleton import Occupancy, SkeletonOptions, _State

    state = _State(0.0, 0.0, 0.0, 0.0, [1] * 20, 1, 0, 0, 0, 0, Occupancy(), Occupancy())
    preview = seat_routes.preview_phrase(
        state, 20, 40, 40, [90.0] * 40, slots, SkeletonOptions(beam=12)
    )
    assert preview, preview
    assert preview["next_best_far"] >= 0
    assert preview["next_radius"] > 0.0
    assert 0.0 <= preview["next_fresh"] <= 1.0
    assert preview["next_exit_options"] >= 1


def test_a_route_fingerprint_separates_two_paths_to_the_same_exit() -> None:
    """Landing plus handover is not an identity.

    Two routes can end within a tile of each other on the same heading and still
    have gone round opposite sides of the chart. Replay used to accept the old
    signature, which proved only that both ended in the same place.
    """
    from adofai_layout.skeleton import Occupancy, _State

    def make(points):
        state = _State(0.0, points[-1][0], points[-1][1], 90.0, [], 1, 0, 0, 0, 0,
                       Occupancy(), Occupancy())
        return seat_routes.Route(
            signs=(1,), points=tuple(points), end=points[-1], start=points[0],
            exit=90.0, net_turn=90.0, far=0, short=0, tiny=0, twirls=1,
            progress=1.0, fresh=0.5, returns=False, radius_end=math_hypot(points[-1]),
            radius_start=0.0, cost=1.0, landing_error=1.0, state=state,
        )

    straight = make([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)])
    around = make([(0.0, 0.0), (-10.0, 0.0), (-10.0, 10.0), (10.0, 10.0)])
    assert straight.end == around.end and straight.exit == around.exit
    assert seat_routes.route_identity(straight)["path_hash"] != seat_routes.route_identity(around)["path_hash"]


def test_the_layered_key_never_trades_a_crossing_for_twirls() -> None:
    """A weighted sum has an exchange rate; the chain key does not.

    `0.03` and `0.04` for the radius term produced far 6 and far 0 on the same
    chart, and a route that saved two Twirls could buy a cut-back. With a tuple,
    a chain that pays one wide crossing is behind every chain that pays none, no
    matter how cheap it is elsewhere.
    """
    from adofai_layout.skeleton import Occupancy, _State

    def chain(far, twirls, cost):
        state = _State(cost, 40.0, 0.0, 0.0, [], 1, 0, far, 0, twirls,
                       Occupancy(), Occupancy())
        return seat_routes.Chain(
            state=state, log=[], radius=[0.0, 40.0], exits=[0.0], returns=0,
            outward=40.0, tiles=100,
        )

    clean = chain(0, 60, 100.0)
    cheap = chain(1, 0, 1.0)
    assert seat_routes.chain_key(clean, 1875) < seat_routes.chain_key(cheap, 1875)
