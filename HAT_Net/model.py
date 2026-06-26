"""HAT_Net model shim for trainer import compatibility."""

from HAT_Net import HAT_Net_3D_Classifier, build_hat_net_tiny_3d, count_params


class HATNetPCRClassifier(HAT_Net_3D_Classifier):
    """Alias class for parity with other architecture trainers."""


__all__ = [
    "HATNetPCRClassifier",
    "HAT_Net_3D_Classifier",
    "build_hat_net_tiny_3d",
    "count_params",
]
