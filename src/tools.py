import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

CACHE_DIR = Path("data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _get_cache_path(query_params: Dict[str, Any]) -> Path:
    """Create a deterministic cache filename from query parameters."""
    serialized = json.dumps(query_params, sort_keys=True)
    digest = hashlib.md5(serialized.encode("utf-8")).hexdigest()[:12]
    return CACHE_DIR / f"adzuna_{digest}.json"


def _normalize_posting(raw_job: Dict[str, Any], country_code: str) -> Dict[str, Any]:
    """Extract clean, uniform fields from a raw Adzuna job listing."""
    company_info = raw_job.get("company") or {}
    location_info = raw_job.get("location") or {}

    return {
        "job_id": str(raw_job.get("id", "")),
        "title": (raw_job.get("title") or "").strip(),
        "company": (company_info.get("display_name") or "Unknown Employer").strip(),
        "location": (location_info.get("display_name") or "").strip(),
        "created_at": raw_job.get("created") or "",
        "salary_min": raw_job.get("salary_min"),
        "salary_max": raw_job.get("salary_max"),
        "salary_is_predicted": str(raw_job.get("salary_is_predicted", "0")),
        "contract_time": raw_job.get("contract_time") or "",
        "description": (raw_job.get("description") or "").strip(),
        "redirect_url": raw_job.get("redirect_url") or "",
        "country_code": country_code.lower(),
    }


@tool
def search_adzuna_jobs(
    role_query: str,
    location: str,
    country_code: str = "in",
    max_days_old: int = 30,
    results_per_page: int = 50,
) -> Dict[str, Any]:
    """Search live job postings from Adzuna API for a given role and location.

    Args:
        role_query: Job title or keywords to search (e.g., 'Data Analyst').
        location: City, state, or region name (e.g., 'Bangalore', 'Texas').
        country_code: 2-letter lowercase country code ('in', 'us', 'gb', 'ca', 'au', 'de', 'sg').
        max_days_old: Maximum age of postings in days (default 30).
        results_per_page: Number of postings to fetch per API call (max 50).
    """
    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")

    if not app_id or not app_key:
        return {
            "status": "error",
            "error_message": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in .env file.",
            "total_available": 0,
            "postings": [],
        }

    clean_country = country_code.lower().strip() or "in"
    capped_results = min(max(results_per_page, 1), 50)

    cache_key_payload = {
        "role_query": role_query.lower().strip(),
        "location": location.lower().strip(),
        "country_code": clean_country,
        "max_days_old": max_days_old,
        "results_per_page": capped_results,
    }
    cache_file = _get_cache_path(cache_key_payload)

    # Return cached response if available to conserve API quota during testing
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as file_handle:
            cached_data = json.load(file_handle)
            cached_data["source"] = "local_cache"
            return cached_data

    endpoint_url = f"https://api.adzuna.com/v1/api/jobs/{clean_country}/search/1"
    request_params: Dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "what": role_query,
        "max_days_old": max_days_old,
        "results_per_page": capped_results,
        "content-type": "application/json",
    }
    if location and location.strip():
        request_params["where"] = location.strip()

    try:
        response = requests.get(endpoint_url, params=request_params, timeout=15)

        if response.status_code == 429:
            return {
                "status": "rate_limited",
                "error_message": "Adzuna API rate limit or daily quota reached (HTTP 429).",
                "total_available": 0,
                "postings": [],
            }

        response.raise_for_status()
        payload = response.json()

        raw_results = payload.get("results") or []
        normalized_postings: List[Dict[str, Any]] = [
            _normalize_posting(job, clean_country) for job in raw_results
        ]

        result_bundle = {
            "status": "success",
            "source": "live_api",
            "total_available": payload.get("count", len(normalized_postings)),
            "postings": normalized_postings,
        }

        with open(cache_file, "w", encoding="utf-8") as file_handle:
            json.dump(result_bundle, file_handle, indent=2)

        return result_bundle

    except requests.Timeout:
        return {
            "status": "timeout",
            "error_message": "Adzuna API request timed out after 15 seconds.",
            "total_available": 0,
            "postings": [],
        }
    except requests.RequestException as exc:
        return {
            "status": "error",
            "error_message": f"Adzuna API request failed: {str(exc)}",
            "total_available": 0,
            "postings": [],
        }