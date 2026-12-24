"""Clinical text assistance. The caller supplies the transport and authorizes data use."""
from .evaluate import evaluate
from .facts import confirm, propose
from .transport import Client
from .writing import draft, explain

__all__ = ["Client", "confirm", "draft", "evaluate", "explain", "propose"]
