# Paths of the instance files used by the connected-block scripts, in the solver's
# graph/<name>/<name>_originGraph.txt layout. A file that does not exist yet is generated
# exactly as the run scripts generate it (random graphs from their seed; public benchmarks
# from the downloaded files, see benchmark_experiment/README.md).
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RANDOM_DIR = os.path.join(ROOT, "random_experiment")
BENCH_DIR = os.path.join(ROOT, "benchmark_experiment")
for p in (os.path.join(ROOT, "core"), RANDOM_DIR, BENCH_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)


def _origin(folder, name):
    return os.path.join(folder, "graph", name, name + "_originGraph.txt")


def random_name(n, degree, seed):
    from generateRandomGraph_v2 import graph_name
    return graph_name(n, degree, seed)


def random_file(n, degree, seed):
    import calculateGraph as cg
    import generateGraph as gg
    import run_random
    name = random_name(n, degree, seed)
    path = _origin(RANDOM_DIR, name)
    if not os.path.exists(path):
        cg.GRAPH_DIR = gg.GRAPH_DIR = os.path.join(RANDOM_DIR, "graph")
        run_random.build_instance(n, degree, seed)
    return name, path


def bench_file(name):
    path = _origin(BENCH_DIR, name)
    if not os.path.exists(path):
        import bench_io
        import run_bench
        cat = {k: thunk for k, thunk, _, _ in bench_io.catalogue(5000)}
        run_bench.materialise(name, cat[name])
    return path
