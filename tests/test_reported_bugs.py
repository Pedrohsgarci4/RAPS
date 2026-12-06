import pytest

from raps.engine import Engine
from raps.job import Job, JobState, job_dict
from raps.sim_config import SingleSimConfig
from raps.utils import next_arrival

pytestmark = pytest.mark.nodata


@pytest.fixture(autouse=True)
def reset_arrival_clock():
    yield
    if hasattr(next_arrival, "next_time"):
        del next_arrival.next_time


def make_job(id, nodes, submit, wall, limit=None, priority=0, ntx=None, quanta=20, trace_start=0):
    samples = max(1, wall // quanta)
    return Job(job_dict(
        id=id, name=f"j{id}", account="acct", nodes_required=nodes, priority=priority,
        cpu_trace=[0.5] * samples, gpu_trace=[0.5] * samples,
        ntx_trace=ntx, nrx_trace=ntx,
        submit_time=submit, time_limit=limit if limit is not None else wall,
        start_time=None, end_time=None, expected_run_time=wall,
        trace_time=wall, trace_start_time=trace_start, trace_end_time=wall, trace_quanta=quanta,
    ))


def make_engine(jobs, time, **cfg):
    engine = Engine(SingleSimConfig.model_validate({"time": time, "noui": True, "seed": 1, **cfg}))
    engine.jobs = jobs
    return engine


def run(engine):
    return list(engine.run_simulation())


def test_easy_backfill_does_not_reorder_queue():
    a = make_job(0, nodes=504, submit=0, wall=100, priority=5)
    low = make_job(1, nodes=504, submit=1, wall=10, priority=1)
    high = make_job(2, nodes=504, submit=2, wall=10, priority=10)
    engine = make_engine([a, low, high], "150s", system="lux", policy="priority", backfill="easy")

    run(engine)

    assert high.start_time is not None
    assert low.start_time is None or high.start_time < low.start_time


def test_easy_shadow_time_uses_earliest_finishing_job():
    x = make_job(0, nodes=200, submit=0, wall=1000)
    y = make_job(1, nodes=200, submit=500, wall=600)
    head = make_job(2, nodes=304, submit=600, wall=100)
    candidate = make_job(3, nodes=104, submit=601, wall=450)
    engine = make_engine([x, y, head, candidate], "1200s", system="lux", policy="fcfs", backfill="easy")

    run(engine)

    assert x.current_state == JobState.COMPLETED
    assert head.start_time == x.end_time


def test_job_is_killed_at_time_limit_when_started_after_zero():
    filler = make_job(0, nodes=504, submit=0, wall=100)
    job = make_job(1, nodes=10, submit=0, wall=300, limit=100)
    engine = make_engine([filler, job], "400s", system="lux", policy="fcfs")

    run(engine)

    assert job.start_time > 0
    assert job.current_state == JobState.TIMEOUT
    assert job.end_time - job.start_time <= job.time_limit + 1


def test_dilated_job_runs_for_dilated_time():
    job = make_job(0, nodes=2, submit=0, wall=100, limit=1000, ntx=[2.5e11] * 5)
    engine = make_engine([job], "400s", system="lassen", policy="fcfs", simulate_network=True)

    run(engine)

    assert job.dilated
    assert job.slowdown_factor == pytest.approx(2.0)
    assert job.current_state == JobState.COMPLETED
    assert job.end_time - job.start_time >= 200


def test_inter_job_congestion_keeps_job_timing():
    job = make_job(0, nodes=2, submit=0, wall=200, limit=1000, trace_start=40,
                   ntx=[1e8] * 5 + [1e10] * 5)
    engine = make_engine([job], "180s", system="lassen", policy="fcfs", simulate_network=True)

    for tick in engine.run_simulation():
        if job in tick.running:
            assert job.current_run_time == tick.current_timestep - job.start_time
            assert job.trace_start_time == 40

    congestion = dict(engine.net_congestion_history)
    assert congestion[170] > congestion[10]
