"""OATU (Outcome-Aware Trajectory Uncertainty), phase E0 + E1 only.

docs/OATU_Technical_Proposal_Math_Pseudocode_Experiments_2026-11-22.md, section 12: this package implements the
reproduction/instrumentation checks (E0) and counterfactual candidate branching with held-out oracle headroom (E1)
on VLABench. It deliberately contains NO impact estimator, NO outcome critic and NO online selector: those are gated
on E1 showing selection headroom over the medoid (doc sections 0.2, 7 [STOP E1], 10).

Modules
  seeding           deterministic per-(decision, candidate, repeat, step) seeds; order-independent by construction
  records           DecisionRecord / CandidateRecord / BranchOutcome (doc section 5) + JSONL store with unique keys
  simulator_branch  full VLABench snapshot (MuJoCo integration state + task Python state + RNGs), restore, hashes
  policy            seeded N-sample client of the ``oatu`` server mode, medoid selector (ccs.py, unchanged)
  flow_server       server-side sampler: per-request seed + read-only capture of (x_tau, v_tau) (runs in .venv-openpi)
  collect           E1 step 1: medoid_h8 source rollouts, snapshot + candidates at every decision
  branch            E1 step 2: restore snapshot, execute h actions of candidate j, frozen medoid_h8 continuation
  headroom          E1 step 3: leave-one-repeat-out oracle headroom vs medoid, episode-cluster bootstrap
  synthetic         CPU stand-ins (env with snapshots, seeded client) for dry runs and tests
"""

PROTOCOL_ID = "oatu_v0_e1"
