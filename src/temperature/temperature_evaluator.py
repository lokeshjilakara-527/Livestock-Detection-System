
from dataclasses import dataclass


@dataclass(frozen=True)
class TemperatureThreshold:
    """Configured limits in Celsius for a specific species and method."""
    minimum_c: float
    maximum_c: float

    def __post_init__(self):
        if self.minimum_c >= self.maximum_c:
            raise ValueError(
                "minimum_c must be lower than maximum_c."
            )


def evaluate_temperature(
    temperature_c: float,
    thresholds: TemperatureThreshold,
    is_simulated: bool = False,
) -> dict:
    """
    Evaluate a temperature against configured limits.

    The limits must be appropriate for the species, measurement
    location, and measurement method. This function does not
    establish veterinary thresholds.
    """
    if not isinstance(temperature_c, (int, float)):
        raise TypeError("temperature_c must be numeric.")

    if not -50 <= temperature_c <= 150:
        raise ValueError("Temperature is outside the supported range.")

    if is_simulated:
        status = "simulated"
    elif temperature_c < thresholds.minimum_c:
        status = "below_configured_range"
    elif temperature_c > thresholds.maximum_c:
        status = "above_configured_range"
    else:
        status = "within_configured_range"

    return {
        "temperature_c": float(temperature_c),
        "minimum_c": thresholds.minimum_c,
        "maximum_c": thresholds.maximum_c,
        "status": status,
        "is_simulated": is_simulated,
        "requires_attention": (
            not is_simulated
            and status in {
                "below_configured_range",
                "above_configured_range",
            }
        ),
    }
