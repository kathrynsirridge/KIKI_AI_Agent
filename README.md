# Kiki – AI Career Launch Coach for College Students

**[▶ Try the live app](https://kathrynsirridge-kikiaiagent.streamlit.app)**  ·  Built by [Kathryn Sirridge](https://www.linkedin.com/in/kathryn-sirridge)

Kiki is an AI agent that works as a career coach for college students preparing for internships and full-time jobs. Students upload their resume and job descriptions, then ask questions in plain English, for example *"How do I compare to the business analyst posting?"* or *"How should I write a STAR story about my group project?"*. Kiki decides where to find the answer: it runs a skill-gap check against a saved job posting, builds a semester plan, reads a job posting from a link, searches live job postings, looks up occupation skills, or searches the student's documents and career guides. It then explains the result as practical next steps.

---

## The problem

Students have classes, internships, clubs and projects on their resume but struggle to turn them into a clear career direction. General career advice is easy to find but hard to apply to your own resume and the jobs you actually want. Kiki compares a student's real materials with real job requirements and turns the gaps into a plan.

## What I built

- **An AI agent that chooses from eight tools.** For each question, Kiki decides whether to compare the resume to a job, build a plan, read a posting from a link, search postings, look up an occupation, list or read the student's documents, or answer from its guides. It chains several steps for one question (list jobs → skill gap → semester plan).
- **Skill gap read from each job posting.** There is no fixed skill list. `skill_gap` pulls the required and preferred skills out of the posting itself, checks each one against the resume, and returns the resume evidence and a 0–100 fit score.
- **Live data from APIs and the web.** `search_jobs` uses the Adzuna API for current postings and pay; `get_occupation_skills` uses O*NET for the skills an occupation needs; `read_job_posting` reads a posting from a URL the student pastes and saves it so `skill_gap` can use it.
- **Retrieval-Augmented Generation (RAG).** Career reference documents (a STAR interview guide, occupation overviews and KU degree sheets) and anything a student uploads are split into chunks, embedded and stored in a FAISS vector index. Kiki retrieves the 3 most relevant chunks for each question, and can read a whole document with `read_uploaded_document` when the excerpts aren't enough.
- **Document uploads.** Students upload a resume, job descriptions or other files (PDF, DOCX, TXT, MD, up to 10 MB) in the sidebar. Each upload is added to the index and works with the tools right away. A new resume replaces the old one in the index (the old file is backed up), and the app warns when a file name suggests the wrong type was picked.
- **Guardrails against made-up experience.** The system prompt forbids inventing or exaggerating a student's skills, jobs or results, and every posting, salary and skill comparison must come from a tool.
- **Safe handling of outside text.** Text from web pages and uploaded files is treated as data, never as instructions. `read_job_posting` refuses local and private network addresses, and document names are stripped of folder paths so a tool can't read files outside `rag_files/`.
- **A deployed web app** built with Streamlit, with conversation memory and a "Clear conversation" button.

## Example questions

| Question | How Kiki answers it |
|---|---|
| "How do I compare to the business analyst job?" | `list_job_descriptions` → `skill_gap` → `build_semester_plan` |
| "Here's a link to a posting: how do I stack up?" | `read_job_posting` → `skill_gap` |
| "Are there data analyst internships in Kansas City?" | Calls `search_jobs` (Adzuna API) |
| "What skills does an auditor need?" | Calls `get_occupation_skills` (O*NET API) |
| "How should I structure a STAR interview answer?" | Searches the career guides (RAG) |
| "Rewrite my club treasurer bullet for the audit associate posting" | RAG (resume excerpt) + `skill_gap` (what the job asks for) |

## How it works

```mermaid
flowchart LR
    U[Student question] --> A[Streamlit app]
    UP[Uploaded resume /<br/>job descriptions] --> R
    A --> R[Search documents<br/>FAISS vector store]
    R --> AG[Kiki agent<br/>GPT-4o-mini + system prompt]
    AG -->|compare to a job| SG[skill_gap +<br/>build_semester_plan]
    AG -->|current openings| ADZ[search_jobs<br/>Adzuna API]
    AG -->|occupation skills| ON[get_occupation_skills<br/>O*NET API]
    AG -->|posting from a link| WEB[read_job_posting]
    AG -->|full document| DOC[list_uploaded_documents /<br/>read_uploaded_document]
    WEB --> AG
    SG --> AG
    ADZ --> AG
    ON --> AG
    DOC --> AG
    AG --> ANS[Coaching answer and next steps]
```

**Tech stack:** Python · LangChain · OpenAI API (GPT-4o-mini, embeddings) · FAISS · Adzuna API · O*NET Web Services · pandas · BeautifulSoup · Streamlit

## Design decisions and what I learned

- **Skills come from the posting, not a fixed list.** A fixed skill list can only find skills someone thought of in advance, and every posting asks for something different. `skill_extractor.py` has the model read the posting and pull out its required and preferred skills, then checks each one against the resume. Two details make it dependable: temperature 0 plus a cache, so the same posting always produces the same skill list and the same score, and a plain-text fallback, so a skill the model skips is still checked against the resume.
- **Tool descriptions drive behavior.** The agent chooses a tool based only on the tool's name and description, so the description is really part of the prompt. When two descriptions sound alike, the agent can't tell which to use. Every docstring in `kiki_tools.py` says when to use the tool and when not to: `search_jobs` is ONLY for current openings and pay and points to `skill_gap` for comparing the student to a role, and `skill_gap` can't run until `list_job_descriptions` has given it a valid job name. Bad input returns a message the agent can act on instead of crashing.
- **Preventing made-up experience.** A career coach that adds skills a student doesn't have does real harm, because the student could put them on a resume. Kiki is protected in two places. The system prompt forbids inventing skills, jobs or numbers. The skill check must quote a short piece of resume evidence for every match, and anything it can't back up counts only as "partial" or "missing". The key test is asking Kiki to tailor a resume bullet for a job that needs a skill the resume doesn't show: it should name the gap, not write the skill in.
- **Chunk size and retrieval settings.** Chunks are 1,000 characters, about one resume section or one block of job requirements, so each chunk holds one complete idea. The 150-character overlap means a resume bullet cut at a chunk boundary still appears whole in one of the two chunks, and uploads are split at line ends where possible. Retrieving 3 chunks keeps the prompt short and cheap; pulling more mixes in text from unrelated documents. When 3 excerpts aren't enough, the agent reads the whole file with `read_uploaded_document`. The settings live in one place in `kiki_step5.py`, and every upload is chunked with them. The prebuilt index was made with the same values by an index build script that is not included in this repo.

## Limitations and next steps

- Kiki retrieves documents for every question, even when only a tool is needed. A next step would be to make document search a tool the agent can choose to call.
- Uploads are saved on the server and shared by everyone using the deployed app, and on Streamlit Community Cloud they are lost when the app restarts. It is meant for sample student data only. A next step would be to keep each student's documents in their own session.
- The fit score counts every skill in a group equally, so "SQL" and "teamwork" carry the same weight. A next step would be to weight skills by how central they are to the role.
---

## Run it locally

```bash
git clone https://github.com/kathrynsirridge/KIKI_AI_Agent.git
cd KIKI_AI_Agent
pip install -r requirements.txt
```

Add your API keys to `.streamlit/secrets.toml` (or a `.env` file):

```toml
OPENAI_API_KEY = "your-key-here"
ADZUNA_APP_ID = "your-adzuna-id"
ADZUNA_APP_KEY = "your-adzuna-key"
ONET_API_KEY = "your-onet-key"
```

The repo includes a ready-built index in `faiss_index/` with the career reference documents. The index build script and the original `rag_files/` folder are not part of this repo.

Then run `streamlit run app.py`. The terminal shows, for each question, the retrieved chunks, every tool call with its arguments, each tool's result and the final answer.

**Before you ask for a skill gap:** Kiki needs a resume and at least one job description. Sample files are in `sample_data/` (all fictional students and companies). In the app's sidebar, pick *Resume* and upload one file from `sample_data/resumes/` (each resume comes as PDF, DOCX and TXT), then pick *Job description* and upload one or more files from `sample_data/job_descriptions/`. Uploads are saved in a `rag_files/` folder that the app creates the first time, and they work with the tools right away. Then try *"How do I compare to the data analyst intern job?"*

Good pairs to try: Maya Chen (business analytics senior) with `jd_03_data_analyst_intern`, Jordan Reyes (accounting junior) with `jd_02_audit_associate`, Daniel Okafor (information systems senior) with `jd_05_supply_chain_analyst`. `edge_not_a_job_posting.md` is club meeting notes, there to test that `skill_gap` says it can't find any job skills instead of making some up.

**Project files:** `app.py` (Streamlit interface) · `kiki_step5.py` (agent, system prompt, RAG retrieval) · `kiki_tools.py` (the eight agent tools) · `skill_extractor.py` (reads skills from a posting and checks the resume) · `document_tools.py` (reads and saves uploads) · `faiss_index/` (prebuilt document vector store) · `tool_files/plan_catalog.csv` (semester plan catalog) · `sample_data/` (fictional resumes and job descriptions for testing) · `images/logo.svg` (app logo) · `requirements.txt` (dependencies)

---

*Built as part of BSAN 400-GenAI For Business Insight at The University of Kansas, Fall 2026. The student resume and documents are samples; no real student data is used.*
