from .base import ConsensusEngine
from .pow import ProofOfWork
from .pos import ProofOfStake
from .pbft import PBFT
from .pofl import ProofOfFederatedLearning

ENGINES = {
    "pow": ProofOfWork,
    "pos": ProofOfStake,
    "pbft": PBFT,
    "pofl": ProofOfFederatedLearning,
}

__all__ = ["ConsensusEngine", "ProofOfWork", "ProofOfStake", "PBFT",
           "ProofOfFederatedLearning", "ENGINES"]
