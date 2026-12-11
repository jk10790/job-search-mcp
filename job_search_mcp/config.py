"""Tunable limits and defaults. Plain attributes so tests can override them."""

from dataclasses import dataclass


@dataclass
class Settings:
    resume_min_words: int = 200
    resume_max_words: int = 1000
    resume_recommended_min_words: int = 300
    resume_recommended_max_words: int = 800
    resume_header_max_lines: int = 8
    resume_section_name_mappings: str | None = None
    tailoring_intensity_default: str = "medium"
    tailoring_validation_mode: str = "rules"
    humanizer_enabled: bool = True

    discover_ats_feed_ttl_minutes: int = 30
    discover_max_hydration_fetches: int = 400
    discover_max_provider_postings: int = 2000
    discover_query_cache_hours: int = 6
    discover_posting_recent_ttl_hours: int = 12
    discover_posting_stale_ttl_hours: int = 72
    discover_max_survivors: int = 200
    discover_max_display_results: int = 20
    discover_remote_scope_terms: str = "united states,usa,us,u.s.,americas,north america,anywhere,global,worldwide"
    discover_min_extracted_text_chars: int = 350
    discover_bookkeeping_tags: str = "harvested,resolved"
    discover_role_expansion_version: str = "v1"

    @property
    def discover_bookkeeping_tags_list(self) -> list[str]:
        return [tag.strip().lower() for tag in self.discover_bookkeeping_tags.split(",") if tag.strip()]

    @property
    def discover_remote_scope_terms_list(self) -> list[str]:
        return [term.strip().lower() for term in self.discover_remote_scope_terms.split(",") if term.strip()]


settings = Settings()
