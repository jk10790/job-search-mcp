"""Turning a `FitContext` / `TailorContext` into plain JSON and back.

`pipeline_runs` (job_search_mcp/storage/user_store.py) parks a suspended run's
context between the prepared prompt going out and the completion coming back
-- possibly across a process restart, since the whole point is that killing
the process between suspend and resume loses nothing. That means the context
has to survive a JSON round-trip, and `services` cannot: it holds live
provider clients, so it is a declared pipeline seed (see
`job_search_mcp/pipelines/context.py`) that the caller re-supplies on resume
rather than something this module ever touches.

Everything else on the two contexts is either already JSON-safe (str, int,
bool, list-of-str, None) or a pydantic model (`ParsedResume`, `AnalyzedJD`,
`FitEvaluation`, `ResumeValidation`). For the pydantic fields this module does
not reach for a generic pickler -- an opaque blob that cannot be inspected or
migrated is exactly what a resumable pipeline should not depend on. Instead
each field is round-tripped through the model's own `model_dump(mode="json")`
/ `model_validate`, which is already the explicit, versioned, inspectable
representation the model class defines -- and which field name maps to which
model class is a closed table (`_MODEL_FIELDS`) below, not something guessed
from the runtime type. Every field travels only as part of a whole context.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Optional, Tuple, Type

from pydantic import BaseModel

from ..models.agent_models import (
    AnalyzedJD,
    ParsedResume,
    ResumeValidation,
)
from ..models.resume import FitEvaluation
from .context import FitContext, FitRequest, PipelineServices, TailorContext, TailorRequest

# Which context field holds which pydantic model. Closed and explicit: a new
# pydantic-valued field added to FitContext/TailorContext without an entry
# here is a bug this module should surface (KeyError-free but silently wrong)
# rather than paper over by introspecting the runtime type.
_MODEL_FIELDS: Dict[str, Type[BaseModel]] = {
    "parsed_resume": ParsedResume,
    "analyzed_jd": AnalyzedJD,
    "evaluation": FitEvaluation,
    "validation": ResumeValidation,
}

# Every other field on either context is a plain JSON-safe value already and
# needs no conversion at all.
_FIT_CONTEXT_FIELDS: Tuple[str, ...] = (
    "resume_text",
    "parsed_resume",
    "analyzed_jd",
    "evaluation",
    "coverage_rejections",
)
_TAILOR_EXTRA_FIELDS: Tuple[str, ...] = (
    "original_resume_text",
    "tailored_resume",
    "current_draft_text",
    "validation",
    "application_id",
)
_TAILOR_CONTEXT_FIELDS: Tuple[str, ...] = _FIT_CONTEXT_FIELDS + _TAILOR_EXTRA_FIELDS


def _model_to_dict(value: Optional[BaseModel]) -> Optional[Dict[str, Any]]:
    return value.model_dump(mode="json") if value is not None else None


def _model_from_dict(model_cls: Type[BaseModel], data: Optional[Dict[str, Any]]) -> Optional[BaseModel]:
    return model_cls.model_validate(data) if data is not None else None


def _field_to_dict(name: str, value: Any) -> Any:
    model_cls = _MODEL_FIELDS.get(name)
    return _model_to_dict(value) if model_cls is not None else value


def _field_from_dict(name: str, value: Any) -> Any:
    model_cls = _MODEL_FIELDS.get(name)
    return _model_from_dict(model_cls, value) if model_cls is not None else value


def request_to_dict(request: Any) -> Dict[str, Any]:
    """A `FitRequest`/`TailorRequest` as a plain dict.

    Both are plain dataclasses of JSON-safe fields (str, bool, int, Optional,
    list-of-str) -- `dataclasses.asdict` is the exact, inspectable transform
    the dataclass already defines, not a generic serializer.
    """
    return dataclasses.asdict(request)


def fit_request_from_dict(data: Dict[str, Any]) -> FitRequest:
    return FitRequest(**data)


def tailor_request_from_dict(data: Dict[str, Any]) -> TailorRequest:
    return TailorRequest(**data)


def fit_context_to_dict(context: FitContext) -> Dict[str, Any]:
    """Everything `FitContext` holds except `services`."""
    return {
        "kind": "fit",
        "request": request_to_dict(context.request),
        "fields": {name: _field_to_dict(name, getattr(context, name)) for name in _FIT_CONTEXT_FIELDS},
    }


def fit_context_from_dict(data: Dict[str, Any], *, services: PipelineServices) -> FitContext:
    """Rebuild a `FitContext` from `fit_context_to_dict`'s output plus a fresh `services`."""
    context = FitContext(request=fit_request_from_dict(data["request"]), services=services)
    for name, value in (data.get("fields") or {}).items():
        setattr(context, name, _field_from_dict(name, value))
    return context


def tailor_context_to_dict(context: TailorContext) -> Dict[str, Any]:
    """Everything `TailorContext` holds except `services`."""
    return {
        "kind": "tailor",
        "request": request_to_dict(context.request),
        "fields": {name: _field_to_dict(name, getattr(context, name)) for name in _TAILOR_CONTEXT_FIELDS},
    }


def tailor_context_from_dict(data: Dict[str, Any], *, services: PipelineServices) -> TailorContext:
    """Rebuild a `TailorContext` from `tailor_context_to_dict`'s output plus a fresh `services`."""
    context = TailorContext(request=tailor_request_from_dict(data["request"]), services=services)
    for name, value in (data.get("fields") or {}).items():
        setattr(context, name, _field_from_dict(name, value))
    return context


__all__ = [
    "request_to_dict",
    "fit_request_from_dict",
    "tailor_request_from_dict",
    "fit_context_to_dict",
    "fit_context_from_dict",
    "tailor_context_to_dict",
    "tailor_context_from_dict",
]
