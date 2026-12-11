"""SQLite-backed cache for parsed resumes, analyzed JDs, and tailored outputs."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional

from ..storage.cache_store import get_cache_store
from ..utils.logger import logger


class AgentCache:
    """Durable cache for workflow artifacts."""

    PARSED_RESUME_NAMESPACE = "parsed_resume"
    ANALYZED_JD_NAMESPACE = "analyzed_jd"
    TAILORED_RESUME_NAMESPACE = "tailored_resume"
    FIT_NAMESPACE = "fit_evaluation"

    # Bump to retire every earlier tailored entry (they were built without the
    # run's user and confirmed facts in the key, some from a machine-wide file).
    TAILORING_KEY_VERSION = "v2"

    def __init__(self):
        self.cache_store = get_cache_store()

    def _hash_resume(self, resume_text: str) -> str:
        return hashlib.sha256(resume_text.encode()).hexdigest()[:16]

    def _parsed_resume_cache_key(self, resume_text: str) -> str:
        return f"text:{self._hash_resume(resume_text)}"

    def _hash_jd(self, jd_text: str) -> str:
        return hashlib.sha256(jd_text.encode()).hexdigest()[:16]

    def get_parsed_resume(self, resume_text: str) -> Optional[Dict[str, Any]]:
        cache_key = self._parsed_resume_cache_key(resume_text)
        cached = self.cache_store.get(self.PARSED_RESUME_NAMESPACE, cache_key)
        if cached:
            logger.info("Cache hit for parsed resume", cache_key=cache_key)
            return cached.get("data")
        return None

    def set_parsed_resume(self, resume_text: str, parsed_data: Dict[str, Any]):
        cache_key = self._parsed_resume_cache_key(resume_text)
        resume_hash = self._hash_resume(resume_text)
        self.cache_store.put(
            self.PARSED_RESUME_NAMESPACE,
            cache_key,
            {
                "data": parsed_data,
                "resume_hash": resume_hash,
            },
        )
        logger.debug("Cached parsed resume", cache_key=cache_key)

    def _analyzed_jd_key(self, jd_text: str) -> str:
        # Versioned: analyses made before must-haves existed are never reused.
        return f"mh1_{self._hash_jd(jd_text)}"

    def get_analyzed_jd(self, jd_text: str) -> Optional[Dict[str, Any]]:
        cache_key = self._analyzed_jd_key(jd_text)
        cached = self.cache_store.get(self.ANALYZED_JD_NAMESPACE, cache_key)
        if cached:
            logger.info("Cache hit for analyzed JD", cache_key=cache_key)
            return cached.get("data")
        return None

    def set_analyzed_jd(self, jd_text: str, analyzed_data: Dict[str, Any]):
        cache_key = self._analyzed_jd_key(jd_text)
        self.cache_store.put(
            self.ANALYZED_JD_NAMESPACE,
            cache_key,
            {"data": analyzed_data, "jd_hash": cache_key},
        )
        logger.debug("Cached analyzed JD", cache_key=cache_key)

    def _fit_cache_key(self, resume_text: str, jd_text: str, must_haves: Any) -> str:
        # The fit prompt reads only the resume, the posting and its must-haves.
        # Bump the prefix when that prompt or the scoring code changes.
        must_haves_hash = hashlib.sha256(json.dumps(must_haves, sort_keys=True, default=str).encode()).hexdigest()[:12]
        return f"fit1_{self._hash_resume(resume_text)}_{self._hash_jd(jd_text)}_{must_haves_hash}"

    def get_fit(self, resume_text: str, jd_text: str, must_haves: Any) -> Optional[Dict[str, Any]]:
        entry = self.cache_store.get(self.FIT_NAMESPACE, self._fit_cache_key(resume_text, jd_text, must_haves))
        return entry.get("evaluation") if entry else None

    def set_fit(self, resume_text: str, jd_text: str, must_haves: Any, evaluation: Dict[str, Any]) -> None:
        self.cache_store.put(
            self.FIT_NAMESPACE, self._fit_cache_key(resume_text, jd_text, must_haves), {"evaluation": evaluation}
        )

    def _tailoring_cache_key(
        self,
        resume_text: str,
        jd_text: str,
        intensity: str,
        refinement_feedback: Optional[str],
        sections_to_tailor: Optional[List[str]],
        current_draft_text: Optional[str] = None,
        target_entry_text: Optional[str] = None,
        protected_entry_texts: Optional[List[str]] = None,
        revert_target_entry: bool = False,
        preserve_sections: Optional[List[str]] = None,
        context_fingerprint: Optional[str] = None,
    ) -> str:
        rh = self._hash_resume(resume_text)
        jh = self._hash_jd(jd_text)
        ref = (refinement_feedback or "").strip()
        ref_h = hashlib.sha256(ref.encode()).hexdigest()[:12]
        draft = (current_draft_text or "").strip()
        draft_h = hashlib.sha256(draft.encode()).hexdigest()[:12]
        target = (target_entry_text or "").strip()
        target_h = hashlib.sha256(target.encode()).hexdigest()[:12]
        protected = "||".join(sorted((entry or "").strip() for entry in (protected_entry_texts or []) if (entry or "").strip()))
        protected_h = hashlib.sha256(protected.encode()).hexdigest()[:12]
        if sections_to_tailor is None or len(sections_to_tailor) == 0:
            sections_key = "full"
        else:
            sections_key = ",".join(sorted(sections_to_tailor))
        intensity_n = (intensity or "medium").lower()
        revert_key = "revert" if revert_target_entry else "normal"
        preserve_h = hashlib.sha256(",".join(sorted(preserve_sections or [])).encode()).hexdigest()[:12]
        # Who the draft was written for and what facts it could use: user id,
        # confirmed skills/metrics and strategy brief (see steps.tailor_resume).
        ctx_h = hashlib.sha256((context_fingerprint or "").encode()).hexdigest()[:16]
        return (
            f"{self.TAILORING_KEY_VERSION}_{rh}_{jh}_{intensity_n}_{ref_h}_{draft_h}_{target_h}_{protected_h}"
            f"_{sections_key}_{revert_key}_{preserve_h}_{ctx_h}"
        )

    def get_tailored_result(
        self,
        resume_text: str,
        jd_text: str,
        intensity: Optional[str] = None,
        refinement_feedback: Optional[str] = None,
        sections_to_tailor: Optional[List[str]] = None,
        current_draft_text: Optional[str] = None,
        target_entry_text: Optional[str] = None,
        protected_entry_texts: Optional[List[str]] = None,
        revert_target_entry: bool = False,
        preserve_sections: Optional[List[str]] = None,
        context_fingerprint: Optional[str] = None,
    ) -> Optional[str]:
        key = self._tailoring_cache_key(
            resume_text, jd_text, intensity or "medium", refinement_feedback, sections_to_tailor, current_draft_text, target_entry_text, protected_entry_texts, revert_target_entry,
            preserve_sections, context_fingerprint,
        )
        entry = self.cache_store.get(self.TAILORED_RESUME_NAMESPACE, key)
        if entry and isinstance(entry.get("tailored_text"), str):
            logger.info("Cache hit for tailored resume", cache_key=key[:24])
            return entry["tailored_text"]
        return None

    def set_tailored_result(
        self,
        resume_text: str,
        jd_text: str,
        tailored_text: str,
        intensity: Optional[str] = None,
        refinement_feedback: Optional[str] = None,
        sections_to_tailor: Optional[List[str]] = None,
        current_draft_text: Optional[str] = None,
        target_entry_text: Optional[str] = None,
        protected_entry_texts: Optional[List[str]] = None,
        revert_target_entry: bool = False,
        preserve_sections: Optional[List[str]] = None,
        context_fingerprint: Optional[str] = None,
    ) -> None:
        key = self._tailoring_cache_key(
            resume_text, jd_text, intensity or "medium", refinement_feedback, sections_to_tailor, current_draft_text, target_entry_text, protected_entry_texts, revert_target_entry,
            preserve_sections, context_fingerprint,
        )
        self.cache_store.put(
            self.TAILORED_RESUME_NAMESPACE,
            key,
            {
                "tailored_text": tailored_text,
                "resume_hash": self._hash_resume(resume_text),
                "jd_hash": self._hash_jd(jd_text),
            },
        )
        logger.debug("Cached tailored resume", cache_key=key[:24])


_agent_cache: Optional[AgentCache] = None


def get_agent_cache() -> AgentCache:
    global _agent_cache
    if _agent_cache is None:
        _agent_cache = AgentCache()
    return _agent_cache
