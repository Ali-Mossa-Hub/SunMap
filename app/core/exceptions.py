"""Domain exceptions. The API layer maps them to HTTP responses; internals are never exposed."""


class SunMapError(Exception):
    """Base class for all expected errors."""
    code = "sunmap_error"


class DataValidationError(SunMapError):
    code = "data_validation_error"


class ArtifactError(SunMapError):
    """Artifact missing, incomplete or incompatible."""
    code = "model_unavailable"


class InvalidInputError(SunMapError):
    code = "invalid_input"


class NotFoundError(SunMapError):
    code = "not_found"


class PredictionUnavailableError(SunMapError):
    code = "prediction_unavailable"
