# Phase 0: count the QPU calls Sub would need on real hardware, per size.
#   Variant A (full conditioning on QPU) = piece_solves = sum_C 2**{|R_C|}
#   Variant B (minimal: solve each piece once for the best assignment) = num_components (m)
# Counts are structural (independent of the sub-solver), so we use SA for speed.
import warnings, io, contextlib, json; warnings.filterwarnings("ignore")
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import calculateGraph as cg
from calculateGraph import calculate
from kingsGraph import build_kings_graph_qubo_uniform
from generateGraph import save_instance
cg.TESTRESULT_PATH = "graph/Testresult_phase0.json"
B=150; SEED=52
print("Phase 0 - QPU call accounting (B=%d, one instance/size, SA decomposition)"%B)
print("%-6s %-5s | %-4s %-6s %-4s | %-8s %-8s | %s"%("grid","vars","sep","fixed","free","VarA(full)","VarB(m)","|R_C| per piece"))
for side in (25,35,50):
    n=side*side
    inst=build_kings_graph_qubo_uniform(side,seed=SEED,coef_range=100.0)
    name="KP%dS%d"%(side,SEED)
    with contextlib.redirect_stdout(io.StringIO()):
        save_instance(inst,name,params=dict(kind='kings_paper_uniform',n_side=side,
            n_nodes=n,seed=SEED,coef_range=100.0,actual_degree=inst.G.graph['actual_degree'],connected=True))
        st=calculate(name,usingSimulator=True,num_reads=10,tabu=False,max_block_size=B,
                     pool_runs=20,n_good=10,max_free=12,max_calls=200000,force_fix=False,
                     pool_mode="budgeted",pool_budget=B,lns_baseline=False,
                     unconstrained_baseline=False,seed=1000+SEED)
    m=st['num_components']; A=st['piece_solves']; rc=st.get('component_free_sizes',[])
    rc_nonzero=[x for x in rc if x>0]
    print("%dx%-2d %-5d | %-4d %-6d %-4d | %-8d %-8d | nonzero:%s (max %d)"%(
        side,side,n,st['s'],st['s_fixed'],st['s_free'],A,m,
        sorted(rc_nonzero,reverse=True)[:8], (max(rc) if rc else 0)),flush=True)
print("\nInterpretation:")
print("  VarA(full)=QPU does full conditioning (sum 2**{|R_C|}); VarB(m)=minimal compose (1 solve/piece).")
print("  Tiling: independent pieces pack into one QPU call (approx 24 pieces/call @ approx 230 qubits on 5640).")
