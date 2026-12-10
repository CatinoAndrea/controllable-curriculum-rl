# Modified for this distribution: reduced OOD environment set or registration stub.
# Original Minimax attribution and Apache-2.0 license are retained.
"""Registration is unnecessary for directly constructed benchmark environments."""
def register(**kwargs):
    return lambda cls: cls
