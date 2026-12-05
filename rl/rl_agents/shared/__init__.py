"""Code shared by every learning architecture (TD, DQN, ...).

``checkpoints`` holds the atomic-write and metadata-validation helpers behind
each architecture's own ``save_checkpoint`` / ``load_checkpoint``.
``self_play`` holds the base training config, the self-play loop, and the
random-baseline match helper. Nothing here depends on a particular model or on
PyTorch.
"""
