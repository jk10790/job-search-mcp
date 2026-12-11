"""Step implementations for the fit and tailor pipelines.

Each step is a plain function over a context. It reads what the pipeline
guarantees is present and returns what it produced -- no step re-derives an
input, because the engine will not run it out of order.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from ..config import settings
from ..storage.resume_store import ResumeUnavailable
from ..utils.logger import logger
from .context import TailorContext


# --------------------------------------------------------------------------
# Shared: loading and understanding the inputs
# --------------------------------------------------------------------------


def load_resume(context) -> Dict[str, Any]:
    """The resume text the caller supplied."""
    text = context.request.resume_text
    if not text:
        raise ResumeUnavailable("No resume text was supplied.", code="no_resume")
    produced = {"resume_text": text}
    if isinstance(context, TailorContext):
        produced["original_resume_text"] = text
    return produced


def understand_inputs(context) -> Dict[str, Any]:
    """Parse the resume and analyse the JD.

    Independent of one another, so they run concurrently. Both are cached on
    their own inputs, which is what makes a discovery sweep cheap: the resume
    parse is paid once and reused for every role.
    """
    services = context.services
    with ThreadPoolExecutor(max_workers=2) as executor:
        parse_future = executor.submit(
            services.agent("resume_parser").parse,
            context.resume_text,
            True,
        )
        analyze_future = executor.submit(
            services.agent("jd_analyzer").analyze,
            context.request.jd_text,
            context.request.job_title,
            context.request.company,
        )
        parsed_resume = parse_future.result()
        analyzed_jd = analyze_future.result()

    logger.info(
        "Inputs understood",
        skills=len(parsed_resume.all_skills),
        required=len(analyzed_jd.required_skills),
    )
    return {"parsed_resume": parsed_resume, "analyzed_jd": analyzed_jd}


def evaluate_fit(context) -> Dict[str, Any]:
    """Judge the match. Raises rather than substituting a score.

    The judgement depends only on the resume, the posting and its must-haves, so
    one already recorded for exactly those is reused instead of asking again:
    `tailor_start` right after `fit_record` must not put the same question twice.
    """
    from ..utils.agent_cache import get_agent_cache

    cache = get_agent_cache()
    jd_text = context.analyzed_jd.raw_text or ""
    resume_text = context.resume_text or ""
    must_haves = context.analyzed_jd.must_haves
    recorded = cache.get_fit(resume_text, jd_text, must_haves)
    if recorded:
        from ..models.resume import FitEvaluation

        return {"evaluation": FitEvaluation.model_validate(recorded)}

    evaluation = context.services.agent("fit_evaluator").evaluate_fit(
        context.parsed_resume, context.analyzed_jd
    )
    raw_checks = list(getattr(evaluation, "requirement_checks", None) or [])

    from ..validation import requirements

    report = requirements.build_report(
        context.analyzed_jd.must_haves,
        raw_checks,
        context.resume_text or "",
        model_score=evaluation.score,
        model_should_apply=evaluation.should_apply,
        audit=context.analyzed_jd.must_have_audit,
    )
    evaluation = evaluation.model_copy(
        update={
            "score": report["score"],
            "should_apply": report["should_apply"],
            "requirement_report": report,
            "requirement_checks": [],
        }
    )

    cache.set_fit(resume_text, jd_text, must_haves, evaluation.model_dump())
    return {"evaluation": evaluation}


# --------------------------------------------------------------------------
# Tailoring
# --------------------------------------------------------------------------


def _editing_baseline(context: TailorContext) -> str:
    return context.current_draft_text or context.original_resume_text or context.resume_text or ""


def tailor_resume(context: TailorContext) -> Dict[str, Any]:
    """Rewrite the resume for this role, or edit one entry of an existing draft."""
    from ..utils.agent_cache import get_agent_cache

    request = context.request
    tailor = context.services.agent("resume_tailor")
    intensity = request.intensity or settings.tailoring_intensity_default
    sections = _normalize_sections(request.sections_to_tailor)
    baseline = _editing_baseline(context)

    cache = get_agent_cache()
    cache_args = dict(
        intensity=intensity,
        refinement_feedback=request.refinement_feedback,
        sections_to_tailor=sections,
        current_draft_text=context.current_draft_text,
        target_entry_text=request.target_entry_text,
        protected_entry_texts=request.protected_entry_texts,
        revert_target_entry=request.revert_target_entry,
        preserve_sections=request.preserve_sections,
        context_fingerprint=_tailoring_fingerprint(context),
    )
    cached = cache.get_tailored_result(context.resume_text, request.jd_text, **cache_args)
    if cached is not None:
        logger.info("Using cached tailored resume")
        return {"tailored_resume": cached}

    if context.current_draft_text and request.target_entry_text and request.revert_target_entry:
        result = tailor.revert_single_entry(
            current_resume_text=baseline,
            original_resume_text=context.original_resume_text or context.resume_text,
            target_entry_text=request.target_entry_text,
            preserve_sections=request.preserve_sections,
            protected_entry_texts=request.protected_entry_texts,
        ) or baseline
    elif request.refinement_feedback and context.current_draft_text and request.target_entry_text:
        result = tailor.refine_single_entry(
            current_resume_text=baseline,
            original_resume_text=context.original_resume_text or context.resume_text,
            target_entry_text=request.target_entry_text,
            feedback=request.refinement_feedback,
            analyzed_jd=context.analyzed_jd,
            preserve_sections=request.preserve_sections,
            protected_entry_texts=request.protected_entry_texts,
        ) or baseline
    else:
        result = tailor.tailor(
            context.original_resume_text or context.resume_text,
            context.parsed_resume,
            context.analyzed_jd,
            context.evaluation,
            intensity=intensity,
            refinement_feedback=request.refinement_feedback,
            current_draft_text=context.current_draft_text,
            preserve_sections=request.preserve_sections,
            protected_entry_texts=request.protected_entry_texts,
        )
        if sections and not request.target_entry_text:
            from ..utils.resume_parser import merge_resume_sections, parse_resume_sections

            result = merge_resume_sections(
                parse_resume_sections(baseline),
                parse_resume_sections(result),
                sections,
            )

    cache.set_tailored_result(context.resume_text, request.jd_text, result, **cache_args)
    return {"tailored_resume": result}


def _tailoring_fingerprint(context: TailorContext) -> str:
    return json.dumps({"user": context.request.local_user_id}, sort_keys=True)


def humanize(context: TailorContext) -> Dict[str, Any]:
    """Single pass to soften templated phrasing.

    The only rewrite after the draft. A critique/revise pair used to run as well,
    on a truncated copy, and three sequential rewrites drift further from the
    candidate's voice than one does.
    """
    if not settings.humanizer_enabled:
        return {}
    return {
        "tailored_resume": context.services.agent("humanizer").humanize(
            context.original_resume_text or context.resume_text,
            context.tailored_resume,
        )
    }


def validate(context: TailorContext) -> Dict[str, Any]:
    """Check the draft against the source with the deterministic rules."""
    from ..validation import validate_tailored_resume

    validation = validate_tailored_resume(
        original_resume=context.original_resume_text or context.resume_text or "",
        tailored_resume=context.tailored_resume or "",
        jd_text=context.request.jd_text or "",
        analyzed_jd=context.analyzed_jd,
    )
    return {"validation": validation}


def enforce_grounding(context: TailorContext) -> Dict[str, Any]:
    """Remove numeric claims the rules could not trace to a source.

    Detection alone is not enough. An earlier version of this pipeline flagged
    fabricated metrics and then handed the user the draft with them still in it;
    on a real resume that produced "99.9% uptime" and "sub-200ms p95 latency"
    against a resume containing neither.

    The removal is targeted: the rules supply the exact offending strings, so
    this is a find-and-soften edit rather than another whole-document rewrite,
    and it costs nothing at all when the draft is already clean.
    """
    flagged = list((getattr(context.validation, "metric_provenance", None) or {}).get("flagged") or [])
    if not flagged:
        return {}

    logger.warning("Removing unverified metrics from draft", metrics=flagged)
    cleaned = context.services.agent("resume_tailor").strip_unverified_metrics(
        context.tailored_resume, flagged
    )
    if not cleaned:
        return {}

    # Re-check once. If something survived, the validation the user sees still
    # reports it rather than the pipeline quietly claiming success.
    from ..validation import validate_tailored_resume

    revalidated = validate_tailored_resume(
        original_resume=context.original_resume_text or context.resume_text or "",
        tailored_resume=cleaned,
        jd_text=context.request.jd_text or "",
        analyzed_jd=context.analyzed_jd,
    )
    still = list((revalidated.metric_provenance or {}).get("flagged") or [])
    if still:
        logger.warning("Unverified metrics survived the removal pass", metrics=still)
    return {"tailored_resume": cleaned, "validation": revalidated}


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------


def track_application(context: TailorContext) -> Dict[str, Any]:
    """Record the application against the user's tracker."""
    from ..storage.user_store import record_application

    if not context.request.track_application:
        return {}
    job_title = (context.request.job_title or "").strip() or (
        getattr(context.analyzed_jd, "job_title", None) or "Job Application"
    )
    company = (context.request.company or "").strip() or (
        getattr(context.analyzed_jd, "company", None) or "Unknown"
    )
    return {
        "application_id": record_application(
            job_title=job_title,
            company=company,
            user_id=context.request.local_user_id,
            job_url=context.request.job_url or "",
            fit_score=context.evaluation.score if context.evaluation else None,
        )
    }


def _normalize_sections(sections: Optional[List[str]]) -> Optional[List[str]]:
    if sections is None:
        return None
    normalized = [str(s).strip().lower() for s in sections if str(s).strip()]
    return normalized or None
