"""
skill_extractor.py
Reads a job description, pulls out the skills it asks for, and compares them
to a student's resume. No hard-coded skill list: the job posting is the source.

Functions only (no classes). Uses the OpenAI API (gpt-4o-mini) like the rest of Kiki.

Main entry points:
    extract_job_skills(job_text)                -> dict of skills found in the posting
    compare_resume_to_job(resume_text, job_text) -> dict with matched / missing skills
    format_fit_report(result)                    -> markdown string for Streamlit or the agent

kiki_tools.skill_gap calls compare_resume_to_job, so the agent uses this automatically.
"""

import hashlib
import json
import os
import re

from openai import OpenAI

MODEL = "gpt-4o-mini"
MAX_CHARS = 12000  # keep long postings / resumes inside a cheap context window
MIN_TEXT_MATCH_LEN = 3  # skills shorter than this ("R", "C", "Go") are too ambiguous for a plain text search

_client = None
_job_skill_cache = {}  # job text hash -> extracted skills, so the same posting always gives the same list


def get_client():
    """Create the OpenAI client once and reuse it."""
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _client


def call_llm_json(system_prompt, user_prompt):
    """
    Send a prompt and get back parsed JSON (dict).
    Returns {} if the API call fails (bad key, timeout, rate limit) or the reply isn't valid JSON,
    so a failed call shows up as "no skills found" instead of crashing the agent.
    """
    try:
        response = get_client().chat.completions.create(
            model=MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        data = json.loads(response.choices[0].message.content)
    except Exception as error:
        print(f"[skill_extractor] LLM call failed: {error}")
        return {}
    return data if isinstance(data, dict) else {}


def clean_text(text):
    """Collapse whitespace and trim to MAX_CHARS."""
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:MAX_CHARS]


def normalize_skill(skill):
    """Lowercase, strip punctuation at the edges, collapse spaces. Used for de-duping."""
    skill = re.sub(r"\s+", " ", str(skill)).strip().lower()
    return skill.strip(" .,;:-•*")


def dedupe_skills(skills):
    """Remove duplicates (case-insensitive) while keeping the original wording and order."""
    seen = set()
    result = []
    for s in skills:
        key = normalize_skill(s)
        if key and key not in seen:
            seen.add(key)
            result.append(str(s).strip())
    return result


# ---------------------------------------------------------------------------
# Step 1: read the job description and pull out the skills it lists
# ---------------------------------------------------------------------------

EXTRACT_SYSTEM_PROMPT = """You extract skills from job descriptions for a college career coach.
Read the posting and list every skill, tool, technology, certification, and ability it asks for.

Rules:
- Only include skills that actually appear in or are clearly required by the posting. Do not invent any.
- Use short names (1-4 words), e.g. "SQL", "Excel pivot tables", "stakeholder communication".
- Split combined items: "Python/R" becomes "Python" and "R".
- "required" = must-have / minimum qualifications / "you have".
- "preferred" = nice-to-have / preferred / "bonus" / "plus".
- If the posting doesn't say, put the skill in "required".
- type is "technical" (tools, software, languages, methods, certifications) or "soft" (communication, teamwork, leadership, etc.).

Return JSON exactly like:
{
  "job_title": "string or empty",
  "required": [{"skill": "SQL", "type": "technical"}],
  "preferred": [{"skill": "Tableau", "type": "technical"}],
  "experience": "e.g. '0-2 years' or empty",
  "education": "e.g. 'Bachelor's in Business Analytics' or empty"
}"""


def extract_job_skills(job_text):
    """
    Read a job description and return the skills it lists.

    Returns:
        {
          "job_title": str,
          "required":  [{"skill": str, "type": "technical"|"soft"}, ...],
          "preferred": [{"skill": str, "type": "technical"|"soft"}, ...],
          "experience": str,
          "education": str,
        }
    """
    job_text = clean_text(job_text)
    if not job_text:
        return {"job_title": "", "required": [], "preferred": [], "experience": "", "education": ""}

    cache_key = hashlib.sha256(job_text.encode("utf-8")).hexdigest()
    if cache_key in _job_skill_cache:
        return _job_skill_cache[cache_key]

    data = call_llm_json(EXTRACT_SYSTEM_PROMPT, f"JOB DESCRIPTION:\n{job_text}")

    required = tidy_skill_list(data.get("required", []))
    preferred = tidy_skill_list(data.get("preferred", []))

    # If a skill shows up in both lists, keep it as required only
    required_keys = {normalize_skill(s["skill"]) for s in required}
    preferred = [s for s in preferred if normalize_skill(s["skill"]) not in required_keys]

    result = {
        "job_title": str(data.get("job_title", "") or ""),
        "required": required,
        "preferred": preferred,
        "experience": str(data.get("experience", "") or ""),
        "education": str(data.get("education", "") or ""),
    }
    if required or preferred:  # don't cache a failed / empty extraction
        _job_skill_cache[cache_key] = result
    return result


def tidy_skill_list(items):
    """Accept list of dicts or plain strings from the model, return clean de-duped dicts."""
    if not isinstance(items, list):
        return []
    cleaned = []
    seen = set()
    for item in items:
        if isinstance(item, dict):
            name = str(item.get("skill", "")).strip()
            kind = str(item.get("type", "technical")).strip().lower()
        else:
            name = str(item).strip()
            kind = "technical"
        if kind not in ("technical", "soft"):
            kind = "technical"
        key = normalize_skill(name)
        if key and key not in seen:
            seen.add(key)
            cleaned.append({"skill": name, "type": kind})
    return cleaned


def all_skill_names(job_skills):
    """Flat list of skill names (required first, then preferred)."""
    names = [s["skill"] for s in job_skills.get("required", [])]
    names += [s["skill"] for s in job_skills.get("preferred", [])]
    return dedupe_skills(names)


# ---------------------------------------------------------------------------
# Step 2: check each extracted skill against the resume
# ---------------------------------------------------------------------------

MATCH_SYSTEM_PROMPT = """You compare a student's resume to a list of skills from a job posting.
For EACH skill in the list, decide whether the resume shows it.

status values:
- "match": the resume clearly shows this skill (same skill, a synonym, or an obvious specific
  version of it, e.g. "PostgreSQL" counts for "SQL", "led a team of 5" counts for "leadership").
- "partial": related but weaker evidence (coursework only, a similar tool, or implied but not stated).
- "missing": no evidence in the resume.

Be honest. Do not mark something as a match without evidence in the resume text.
"evidence" is a short phrase from the resume (under 15 words), or empty if missing.

Return JSON exactly like:
{"results": [{"skill": "SQL", "status": "match", "evidence": "Built SQL queries for sales dashboard"}]}
Include every skill from the list, in the same order, with the skill name unchanged."""


def quick_text_match(skill, resume_text):
    """
    Cheap check: does the skill name appear word-for-word in the resume?
    Skips very short names like "R" or "C", which would match stray letters ("R&D", "Plan C").
    """
    key = normalize_skill(skill)
    if len(key) < MIN_TEXT_MATCH_LEN:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])"
    return re.search(pattern, resume_text.lower()) is not None


def match_skills_to_resume(skill_names, resume_text):
    """
    Return {skill_name: {"status": "match"|"partial"|"missing", "evidence": str}}.
    Uses the LLM so synonyms count (e.g. "PostgreSQL" for "SQL").
    """
    resume_text = clean_text(resume_text)
    if not skill_names:
        return {}
    if not resume_text:
        return {s: {"status": "missing", "evidence": ""} for s in skill_names}

    skill_list = "\n".join(f"- {s}" for s in skill_names)
    data = call_llm_json(
        MATCH_SYSTEM_PROMPT,
        f"SKILLS FROM JOB POSTING:\n{skill_list}\n\nRESUME:\n{resume_text}",
    )

    rows = data.get("results", [])
    if not isinstance(rows, list):
        rows = []

    by_key = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = normalize_skill(row.get("skill", ""))
        status = str(row.get("status", "missing")).lower()
        if status not in ("match", "partial", "missing"):
            status = "missing"
        by_key[key] = {"status": status, "evidence": str(row.get("evidence", "") or "")}

    results = {}
    for skill in skill_names:
        entry = by_key.get(normalize_skill(skill))
        if entry is None:
            # Model skipped this one: fall back to a plain text search
            found = quick_text_match(skill, resume_text)
            entry = {"status": "match" if found else "missing", "evidence": ""}
        elif entry["status"] == "missing" and quick_text_match(skill, resume_text):
            # Model missed an exact mention; trust the text
            entry = {"status": "match", "evidence": entry["evidence"]}
        results[skill] = entry
    return results


# ---------------------------------------------------------------------------
# Step 3: put it together
# ---------------------------------------------------------------------------

def compare_resume_to_job(resume_text, job_text):
    """
    Full pipeline: extract skills from the job posting, then check the resume.

    Returns:
        {
          "job_title": str, "experience": str, "education": str,
          "required":  [{"skill", "type", "status", "evidence"}, ...],
          "preferred": [{"skill", "type", "status", "evidence"}, ...],
          "score": int (0-100),
          "missing_required": [str], "missing_preferred": [str],
        }
    """
    job_skills = extract_job_skills(job_text)
    matches = match_skills_to_resume(all_skill_names(job_skills), resume_text)

    def attach(skills):
        out = []
        for s in skills:
            m = matches.get(s["skill"], {"status": "missing", "evidence": ""})
            out.append({**s, **m})
        return out

    required = attach(job_skills["required"])
    preferred = attach(job_skills["preferred"])

    return {
        "job_title": job_skills["job_title"],
        "experience": job_skills["experience"],
        "education": job_skills["education"],
        "required": required,
        "preferred": preferred,
        "score": fit_score(required, preferred),
        "missing_required": [s["skill"] for s in required if s["status"] == "missing"],
        "missing_preferred": [s["skill"] for s in preferred if s["status"] == "missing"],
    }


def fit_score(required, preferred):
    """
    0-100 score. Required skills weigh 3x preferred. A partial match counts as half.
    """
    points = {"match": 1.0, "partial": 0.5, "missing": 0.0}
    earned = sum(3 * points[s["status"]] for s in required) + sum(points[s["status"]] for s in preferred)
    possible = 3 * len(required) + len(preferred)
    if possible == 0:
        return 0
    return round(100 * earned / possible)


def format_fit_report(result):
    """Turn compare_resume_to_job() output into markdown for Streamlit / the agent."""
    icons = {"match": "✅", "partial": "🟡", "missing": "❌"}
    title = result.get("job_title") or "this role"

    if not result.get("required") and not result.get("preferred"):
        return (f"### Skill fit for {title}\n\n"
                "I couldn't read any skills from this job posting. "
                "Check that the full job description was uploaded, then try again.")

    lines = [f"### Skill fit for {title}: {result.get('score', 0)}/100", ""]

    if result.get("experience"):
        lines.append(f"**Experience asked for:** {result['experience']}")
    if result.get("education"):
        lines.append(f"**Education asked for:** {result['education']}")
    if result.get("experience") or result.get("education"):
        lines.append("")

    for label, key in (("Required skills", "required"), ("Preferred skills", "preferred")):
        skills = result.get(key, [])
        if not skills:
            continue
        lines.append(f"**{label}**")
        for s in skills:
            line = f"- {icons[s['status']]} {s['skill']} ({s['type']})"
            if s.get("evidence"):
                line += f" — _{s['evidence']}_"
            lines.append(line)
        lines.append("")

    if result.get("missing_required"):
        lines.append("**Biggest gaps to close:** " + ", ".join(result["missing_required"]))
    return "\n".join(lines).strip()


if __name__ == "__main__":
    sample_job = """Junior Data Analyst - Acme Corp
    Requirements: Bachelor's in Business Analytics or related field. 0-2 years experience.
    Strong SQL and Excel (pivot tables, VLOOKUP). Experience with Python or R.
    Excellent written communication. Preferred: Tableau or Power BI, familiarity with SAP."""
    sample_resume = """BSAN student. Built PostgreSQL queries and Excel pivot tables for a
    class project on retail sales. Wrote Python scripts with pandas. Presented findings to
    a panel of 20 faculty. Completed SAP S/4HANA coursework."""
    print(format_fit_report(compare_resume_to_job(sample_resume, sample_job)))
