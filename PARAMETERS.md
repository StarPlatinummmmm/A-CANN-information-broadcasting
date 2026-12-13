# Circuit and readout

| Quantity | Setting |
|---|---|
| Arena and time step | 10 × 10 m, 1 ms per training sample |
| Exploration | Seeds 42–44, 400,000 samples per trajectory, 2,000 warm-up steps |
| Theta | 100 steps per cycle. Modulation is 0 or 1 in both the direction and grid circuits. |
| Spatial code | Five modules, adjacent spacing ratio √e, 20 × 20 grid cells and 80 × 80 place cells per module |
| Adaptation | Grid and place strengths 0.5 in both conditions |
| Readout | 32,000 hippocampal features to 2,304 sensory outputs |
| Learning coefficients | 0.53836008 with sweeps and 0.14859943 without sweeps |
| Normalisation | Energy 0.015803739428520203, stabiliser 10⁻⁸, feature softmax gain 8 |
| Evaluation | 51 × 51 test positions, 2,800 stationary steps at theta zero |
| Visited region | Nearest path sample within 0.15 m, including the initial position |

[Configuration](circuit.json), [network assembly](neural_navigation/production.py) and [module constants](neural_navigation/theta_sweep_parameters.py) specify the training circuit. Coordinates in the [compact trajectory files](data/) are fractions of the arena side. Band integration uses double precision. Neural activities and the readout use single precision.

The joint feature vector combines peak-normalised place patterns, weighted by their share of total firing. For a feature vector x and sensory target y, the sequential normalised delta rule is

$$ W_{t+1}=W_t+\frac{cE}{\epsilon+x_t^\top x_t}(y_t-W_tx_t)x_t^\top. $$

[The blocked implementation](neural_navigation/learning.py) solves a triangular system for 500 consecutive residuals while retaining the order of updates. The test suite compares it with sequential updates. The two main conditions use independently selected learning coefficients. For every test position, the prediction error is the Euclidean norm of the residual divided by the norm of the target. Reported region means average over positions, then seeds.
