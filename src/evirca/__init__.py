"""EviRCA: evidence-grounded multi-agent root cause analysis for cloud-native microservices."""
from .config import EviRCAConfig
from .data import Incident, IncidentContext, Reference
from .evidence import Evidence
from .pipeline import Diagnosis, EvidenceSet, EviRCA
from .report import evidence_report
from .selective import SelectiveDiagnoser

__version__ = "0.1.0"

__all__ = ["EviRCA", "EviRCAConfig", "Diagnosis", "EvidenceSet", "Evidence", "Incident", "IncidentContext",
           "Reference", "SelectiveDiagnoser", "evidence_report", "__version__"]
