# -*- coding: utf-8 -*-
"""
generateRandomGraph_v2.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
사용법:
  python generateRandomGraph_v2.py <n_nodes> <degree>

  예: python generateRandomGraph_v2.py 300 3

  → v1과 달리 density 대신 **평균 차수(degree)** 를 입력받는다.
  → 모든 노드에 대한 평균 차수가 입력값과 일치하도록
    간선 수를 고정해 연결 랜덤 그래프를 생성한다.
  → graph/N{노드수}K{degree}S{seed}/ 경로에 저장한다.
  → RUN_EXPERIMENT=True이면 생성 직후 Full vs Sub 실험을 실행한다.

그래프 생성 방식 (v1과 동일한 절차, 간선 수 계산만 다름):
  1. 목표 간선 수를 다음과 같이 계산한다.

       target_edges = round(DEGREE × N_NODES / 2)

     (무방향 그래프에서 평균 차수 = 2 × 간선 수 / 노드 수 이므로,
      간선 수를 위 값으로 고정하면 평균 차수가 DEGREE로 고정된다.)

  2. 모든 노드가 연결되도록 랜덤 spanning tree 형태의 간선
     N_NODES - 1개를 먼저 생성한다.

  3. 아직 연결되지 않은 노드 쌍을 섞은 뒤,
     목표 간선 수에 도달할 때까지 간선을 추가한다.

따라서:
  - 노드 수는 정확히 N_NODES개이다.
  - 간선 수는 target_edges와 정확히 일치한다.
  - 평균 차수는 2 × target_edges / N_NODES로,
    반올림 오차 범위 안에서 입력한 DEGREE와 일치한다.
  - 그래프는 항상 연결되어 있다.

주의:
  연결 그래프는 최소 N_NODES - 1개의 간선이 필요하다.

  따라서 연결 그래프가 가질 수 있는 최소 평균 차수는 다음과 같다.

      minimum_degree = 2 × (N_NODES - 1) / N_NODES  ≈ 2

  예:
      N_NODES = 150
      최소 평균 차수 ≈ 2 × 149 / 150 ≈ 1.987

  또한 단순 그래프의 최대 평균 차수는 N_NODES - 1 (완전 그래프)이다.

분해 가능성 참고 (v6 실측):
  평균 차수 2.4 → s ≈ 0.035n   (여유)
  평균 차수 3.1 → s ≈ 0.10n    (경계선)
  평균 차수 4.0 → s ≈ 0.15n    (실패: s > 22)
  conditioning(2^s)이 성공하려면 DEGREE ≤ ~3 을 권장한다.

QUBO 생성 규약 (v1과 동일):
  - 이차항 Q_ij ~ U(-5, 5)
  - 선형항 Q_ii ~ U(-1, 1)
  - planted 구조 없음
  - 그래프 간선 weight에는 abs(Q_ij)를 저장한다.
"""

import sys
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

import dimod
import networkx as nx
import numpy as np

from generateGraph import BenchmarkInstance, save_instance

import argparse

# ════════════════════════════════════════════════════════════
# [사용자 설정]
# ════════════════════════════════════════════════════════════
SEED = 42

RUN_EXPERIMENT = False
NUM_READS = 10    # 조각 풀이용


def parse_arguments():
    """명령행에서 그래프 생성 설정을 입력받는다."""

    parser = argparse.ArgumentParser(
        description=(
            "지정한 노드 수와 평균 차수에 맞는 연결 랜덤 QUBO 그래프를 "
            "생성합니다."
        )
    )

    parser.add_argument(
        "n_nodes",
        type=int,
        help="생성할 그래프의 노드 수"
    )

    parser.add_argument(
        "degree",
        type=float,
        help="모든 노드에 대한 평균 차수 (약 2 이상, n_nodes-1 이하)"
    )

    return parser.parse_args()


# ════════════════════════════════════════════════════════════
# 목표 간선 수 계산
# ════════════════════════════════════════════════════════════
def calculate_target_edges(n_nodes, degree):
    """
    입력한 평균 차수에 가장 가까운 정수 간선 수를 계산한다.

    무방향 그래프에서:
        평균 차수 = 2 × 간선 수 / 노드 수
      → 간선 수   = 평균 차수 × 노드 수 / 2
    """

    max_edges = n_nodes * (n_nodes - 1) // 2

    target_edges = int(round(degree * n_nodes / 2))

    return target_edges, max_edges


# ════════════════════════════════════════════════════════════
# 연결 랜덤 그래프 생성
# ════════════════════════════════════════════════════════════
def build_connected_random_graph(n_nodes, degree, rng):
    """
    지정한 노드 수와 평균 차수에 맞는 연결 랜덤 그래프를 생성한다.

    1. 랜덤 연결 트리를 만들어 연결성을 보장한다.
    2. 남은 간선 후보를 섞는다.
    3. 목표 간선 수까지 추가한다.
    """

    target_edges, max_edges = calculate_target_edges(
        n_nodes,
        degree
    )

    # 노드가 하나이면 간선 없이 연결 그래프로 볼 수 있다.
    if n_nodes == 1:
        G = nx.Graph()
        G.add_node(0)
        return G, target_edges, max_edges

    minimum_edges = n_nodes - 1
    minimum_degree = 2 * minimum_edges / n_nodes

    # 연결 그래프의 최소 간선 수보다 목표 간선 수가 작은 경우
    if target_edges < minimum_edges:
        raise ValueError(
            "\n지정한 degree로는 연결 그래프를 만들 수 없습니다.\n"
            f"  노드 수                  : {n_nodes}\n"
            f"  요청 평균 차수           : {degree:.6f}\n"
            f"  요청 목표 간선 수        : {target_edges}\n"
            f"  연결에 필요한 최소 간선 수: {minimum_edges}\n"
            f"  가능한 최소 평균 차수    : {minimum_degree:.6f}\n"
            f"\nDEGREE를 최소 {minimum_degree:.6f} 이상으로 설정하세요."
        )

    # 완전 그래프보다 많은 간선을 요구하는 경우
    if target_edges > max_edges:
        raise ValueError(
            "요청 평균 차수가 완전 그래프를 초과합니다. "
            f"목표 간선 수 {target_edges} > 최대 {max_edges}"
        )

    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))

    # ────────────────────────────────────────────────────────
    # 1. 랜덤 연결 트리 생성
    # ────────────────────────────────────────────────────────
    #
    # 노드 순서를 무작위로 섞은 뒤, 첫 노드를 제외한 각 노드를
    # 자신보다 앞에 등장한 노드 중 하나와 연결한다.
    #
    # 따라서:
    #   - 사이클 없이
    #   - 정확히 n-1개의 간선을 가지며
    #   - 모든 노드가 연결된다.
    #
    node_order = list(range(n_nodes))
    rng.shuffle(node_order)

    for index in range(1, n_nodes):
        current_node = node_order[index]

        parent_index = int(rng.integers(0, index))
        parent_node = node_order[parent_index]

        G.add_edge(
            current_node,
            parent_node,
            creation_type="connectivity"
        )

    # ────────────────────────────────────────────────────────
    # 2. 아직 존재하지 않는 모든 간선 후보 생성
    # ────────────────────────────────────────────────────────
    remaining_candidates = [
        (u, v)
        for u, v in combinations(range(n_nodes), 2)
        if not G.has_edge(u, v)
    ]

    # 후보 간선의 순서를 무작위로 섞는다.
    rng.shuffle(remaining_candidates)

    # ────────────────────────────────────────────────────────
    # 3. 목표 간선 수까지 간선 추가
    # ────────────────────────────────────────────────────────
    edges_to_add = target_edges - G.number_of_edges()

    for u, v in remaining_candidates[:edges_to_add]:
        G.add_edge(
            u,
            v,
            creation_type="degree"
        )

    # ────────────────────────────────────────────────────────
    # 4. 생성 결과 검증
    # ────────────────────────────────────────────────────────
    if G.number_of_edges() != target_edges:
        raise RuntimeError(
            "목표 간선 수와 실제 간선 수가 일치하지 않습니다. "
            f"목표={target_edges}, 실제={G.number_of_edges()}"
        )

    if not nx.is_connected(G):
        raise RuntimeError("생성된 그래프가 연결되어 있지 않습니다.")

    return G, target_edges, max_edges


# ════════════════════════════════════════════════════════════
# QUBO 인스턴스 생성
# ════════════════════════════════════════════════════════════
def build_random_instance(
    n_nodes,
    degree,
    seed=None,
    weight_range=(-5.0, 5.0),
    linear_range=(-1.0, 1.0)
):
    """
    평균 차수가 입력값으로 고정된 연결 랜덤 그래프를 생성한 뒤
    각 간선과 정점에 무작위 QUBO 계수를 부여한다.

    planted solution은 사용하지 않는다.
    """

    rng = np.random.default_rng(seed)

    # 지정된 평균 차수에 맞는 연결 랜덤 그래프 생성
    G, target_edges, max_edges = build_connected_random_graph(
        n_nodes,
        degree,
        rng
    )

    Q = {}

    # ────────────────────────────────────────────────────────
    # 이차항 생성
    # ────────────────────────────────────────────────────────
    for u, v in G.edges():
        w = float(rng.uniform(*weight_range))

        # 0에 지나치게 가까우면 실질적으로 상호작용이 없어지므로 보정
        if abs(w) < 1e-12:
            w = 0.1

        # 그래프 분할에서는 상호작용의 세기만 사용
        G[u][v]["weight"] = abs(w)

        # 실제 부호가 포함된 QUBO 계수도 그래프에 저장
        G[u][v]["qubo_weight"] = w

        # QUBO 키의 노드 순서를 항상 작은 번호부터 정렬
        a, b = (u, v) if u < v else (v, u)

        Q[(a, b)] = w

    # ────────────────────────────────────────────────────────
    # 선형항 생성
    # ────────────────────────────────────────────────────────
    for v in G.nodes():
        linear_bias = float(rng.uniform(*linear_range))
        Q[(v, v)] = linear_bias

        # 그래프에서도 선형항을 확인할 수 있도록 저장
        G.nodes[v]["linear_bias"] = linear_bias

    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)

    # 생성 정보 저장
    G.graph["requested_degree"] = degree
    G.graph["actual_degree"] = 2 * G.number_of_edges() / max(1, n_nodes)
    G.graph["actual_density"] = nx.density(G)
    G.graph["target_edges"] = target_edges
    G.graph["max_edges"] = max_edges
    G.graph["seed"] = seed

    return BenchmarkInstance(
        G=G,
        bqm=bqm
    )


# ════════════════════════════════════════════════════════════
# 그래프 이름
# ════════════════════════════════════════════════════════════
def graph_name(n_nodes, degree, seed):
    """
    이름 규약:
      N{노드 수}K{평균 차수}S{seed}   (K = 차수 표기, 소수점은 p로 대체)

    예:
      n_nodes=300, degree=3,   seed=42 → N300K3S42
      n_nodes=300, degree=2.5, seed=42 → N300K2p5S42
    """

    if float(degree).is_integer():
        degree_str = str(int(degree))
    else:
        degree_str = str(degree).replace(".", "p")

    return f"N{n_nodes}K{degree_str}S{seed}"


# ════════════════════════════════════════════════════════════
# 실행: 생성 → 저장 → 옵션 실험
# ════════════════════════════════════════════════════════════
if __name__ == "__main__":
    args = parse_arguments()

    N_NODES = args.n_nodes
    DEGREE = args.degree

    name = graph_name(
        N_NODES,
        DEGREE,
        SEED
    )

    inst = build_random_instance(
        N_NODES,
        DEGREE,
        seed=SEED
    )

    n = inst.G.number_of_nodes()
    m = inst.G.number_of_edges()

    actual_degree = 2 * m / max(1, n)
    actual_density = nx.density(inst.G)

    requested_edges, max_edges = calculate_target_edges(
        N_NODES,
        DEGREE
    )

    print()
    print("════════════════════════════════════════════════════")
    print("[generateRandomGraph_v2] 그래프 생성 완료")
    print("════════════════════════════════════════════════════")
    print(f"이름              : {name}")
    print(f"노드 수           : {n}")
    print(f"최대 가능 간선 수 : {max_edges}")
    print(f"목표 간선 수      : {requested_edges}")
    print(f"실제 간선 수      : {m}")
    print(f"요청 평균 차수    : {DEGREE:.6f}")
    print(f"실제 평균 차수    : {actual_degree:.6f}")
    print(f"실제 밀도         : {actual_density:.6f}")
    print(f"연결 여부         : {nx.is_connected(inst.G)}")
    print("════════════════════════════════════════════════════")
    print()

    save_instance(
        inst,
        name,
        params={
            "kind": "exact_degree_connected_random",
            "n_nodes": N_NODES,
            "requested_degree": DEGREE,
            "actual_degree": actual_degree,
            "actual_density": actual_density,
            "target_edges": requested_edges,
            "actual_edges": m,
            "connected": nx.is_connected(inst.G),
            "seed": SEED,
        }
    )

    if RUN_EXPERIMENT:
        from calculateGraph import calculate

        try:
            # max_block_size는 지정하지 않는다 (None → 0.65n 자동).
            # 작은 값(예: 100)을 강제하면 재귀 분할이 깊어져
            # separator가 커진다 — n=300, d=0.1에서 195→100으로
            # 줄였을 때 s가 99→196으로 커진 것을 실측으로 확인했다.
            calculate(
                name,
                usingSimulator=True,
                num_reads=NUM_READS
            )

        except Exception as e:
            print(
                "[generateRandomGraph_v2] 실험 실패: "
                f"{type(e).__name__}: {e}"
            )

    else:
        print(
            "실험 실행:\n"
            "from calculateGraph import calculate\n"
            f"calculate('{name}')"
        )
