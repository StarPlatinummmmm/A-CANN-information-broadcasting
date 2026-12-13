# Reproduction checks

The local CPU run used Python 3.13, BrainPy 2.9.0, BrainState 0.6.1 and JAX 0.12.1.

| Check | Result |
|---|---|
| Unit tests | Eight passed, including trajectory round-trip, input dimensions and sequential versus blocked learning. |
| Paired training | Seed 42, 500 and 5,000 steps, eight stationary queries. [Errors by region](short-runs.csv) |
| Paired decoding | At 1.2 s, RMS offset over five modules and all time points was 0.0087 m off and 0.2398 m on in MEC, and 0.1417 m off and 0.2844 m on in HPC. |
| Archived results | 115 JSON/CSV aggregates agree. Seed records reproduce 74 aggregate rows and 10 paired tests across two Holm families. |

In this environment, decoding the three compact trajectories reproduced all 7,200,006 original float64 values byte for byte.

The short runs exercise training and the readout. The 400 s and 4,000 s values shown in the reference panels come from the archived cohorts. [Run instructions](../REPRODUCIBILITY.md) cover new 400 s runs.
