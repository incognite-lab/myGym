"""Learning algorithms of the GPU runner. Each one updates one network from a batch of its transitions."""
from myGym.gpu.algos.acktr import ACKTR, ACKTR_PRESETS
from myGym.gpu.algos.multi import MultiAlgorithm, MultiPolicy
from myGym.gpu.algos.ppo import PPO, PPO_PRESETS

ALGORITHMS = {"ppo": PPO, "acktr": ACKTR}
