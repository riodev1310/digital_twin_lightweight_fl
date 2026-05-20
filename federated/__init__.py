__all__ = ["DigitalTwinExperiment"]


def __getattr__(name: str):
    if name == "DigitalTwinExperiment":
        from .orchestration import DigitalTwinExperiment

        return DigitalTwinExperiment
    raise AttributeError(name)
