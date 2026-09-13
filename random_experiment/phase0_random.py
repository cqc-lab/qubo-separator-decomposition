import warnings,io,contextlib,sys; warnings.filterwarnings("ignore")
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import calculateGraph as cg
from calculateGraph import calculate
from generateRandomGraph_v2 import build_random_instance, graph_name
from generateGraph import save_instance
import networkx as nx
cg.TESTRESULT_PATH="graph/Testresult_phase0r.json"
N=1000; B=150; SEED=42
print("Phase 0 (random) - QPU call accounting (n=%d, B=%d)"%(N,B),flush=True)
print("%-4s | %-4s %-5s %-4s | %-9s %-8s"%("deg","sep","fixed","free","VarA(full)","VarB(m)"),flush=True)
for deg in (3,4,6):
    inst=build_random_instance(N,deg,seed=SEED); G=inst.G; name=graph_name(N,deg,SEED)
    row=None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            save_instance(inst,name,params=dict(kind="exact_degree_connected_random",n_nodes=N,
                requested_degree=deg,actual_degree=2*G.number_of_edges()/N,actual_density=nx.density(G),
                actual_edges=G.number_of_edges(),connected=nx.is_connected(G),seed=SEED))
            st=calculate(name,usingSimulator=True,num_reads=10,tabu=False,max_block_size=B,
                pool_runs=20,n_good=10,max_free=12,max_calls=500000,force_fix=False,
                pool_mode="budgeted",pool_budget=B,lns_baseline=False,unconstrained_baseline=False,seed=1000+SEED)
        row="%-4d | %-4d %-5d %-4d | %-9d %-8d"%(deg,st['s'],st['s_fixed'],st['s_free'],st['piece_solves'],st['num_components'])
    except Exception as e:
        row="%-4d | FAILED: %s"%(deg,str(e)[:60])
    print(row,flush=True)
