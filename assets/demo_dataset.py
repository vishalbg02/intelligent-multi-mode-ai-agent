"""
Demo dataset — three synthetic enterprise documents shipped with the app so
judges can try RAG without preparing any PDFs.
"""

DEMO_DOCS: list[tuple[str, str]] = [
    (
        "HR_Policy.pdf",
        """
ACME CORP — HUMAN RESOURCES POLICY (v3.2)

1. LEAVE POLICY
Every full-time employee is entitled to 24 days of paid annual leave per
calendar year. Leave must be requested at least 7 days in advance through
the HR portal. Unused leave of up to 5 days may be carried forward to the
next calendar year; any excess is forfeited.

Sick leave is granted for up to 10 days per year and does not require advance
notice. A medical certificate is required for absences exceeding 2 consecutive
working days.

Maternity leave is 26 weeks fully paid. Paternity leave is 4 weeks fully paid.

2. WORK FROM HOME
Hybrid roles must be in the office at least two days per week. Fully remote
roles must coordinate annual on-site visits with their manager. Equipment
stipends of up to USD 1,000 per year are available for remote employees.

3. EXPENSE REIMBURSEMENT
Claims must be filed within 30 days of incurring the expense. Receipts are
mandatory for any single item above USD 25. Travel for distances over 500 km
requires pre-approval from the line manager.

4. PERFORMANCE REVIEW
Performance reviews are conducted twice per year, in March and September.
Promotion cycles follow each review. Compensation adjustments take effect
on the first of the following month.

5. CODE OF CONDUCT
Harassment, discrimination, and retaliation of any form are strictly
prohibited. Violations should be reported to the Ethics Hotline at
ethics@acme.example.
""".strip(),
    ),
    (
        "Employee_Handbook.pdf",
        """
ACME CORP — EMPLOYEE HANDBOOK

WELCOME
Welcome to ACME Corp. This handbook outlines the day-to-day practices,
benefits, and resources available to you.

ONBOARDING PROCESS
New hires complete a three-day orientation covering:
  • Company history, mission, and product overview
  • Security and compliance training (SOC 2, GDPR basics)
  • Benefits enrolment (health, dental, retirement)
  • IT setup, SSO accounts, and laptop provisioning
A dedicated onboarding buddy is assigned for the first 30 days to help with
day-to-day questions. A 30-day check-in with your manager is mandatory.

WORKING HOURS
Standard hours are 9:00 AM to 6:00 PM, Monday through Friday, with a one-hour
lunch break. Flexible schedules are supported with manager approval. Core
collaboration hours are 11:00 AM to 4:00 PM in your local time zone.

BENEFITS
  • Health insurance (employee + dependents)
  • Dental and vision coverage
  • 401(k) with 6% company match
  • Annual learning budget of USD 1,500
  • Mental-wellness program with 12 free counselling sessions per year
  • Subsidised gym membership

COMMUNICATION CHANNELS
Slack is the primary channel for day-to-day work. Email is reserved for
external correspondence and formal communications. Status updates should be
posted in #team-standup by 10:00 AM local time on working days.

GRIEVANCE PROCESS
Concerns should first be raised with your direct manager. If unresolved,
escalate to your skip-level or to HR (hr@acme.example). Anonymous reports
may be filed through the Ethics Hotline.

EQUIPMENT & ASSETS
All company laptops must run the corporate MDM agent and have full-disk
encryption enabled. Lost or stolen equipment must be reported to IT
(it-help@acme.example) within 24 hours.

OFFBOARDING
On the last working day, return all equipment to the IT team, complete an
exit interview with HR, and revoke external service access. Final settlement
is processed within 45 days of the last working day.
""".strip(),
    ),
    (
        "Project_Proposal.pdf",
        """
PROJECT PROPOSAL — INTELLIGENT MULTI-MODE CONVERSATIONAL AI AGENT

1. OBJECTIVE
Build an enterprise-grade conversational assistant that dynamically routes
each user query to the optimal knowledge source: the model's own knowledge,
real-time web search, or a private document corpus. Deliver an end-to-end
prototype within a 3-hour hackathon window.

2. PROBLEM
Existing chatbots either rely on stale model knowledge, hallucinate facts
when asked about current events, or fail completely on private enterprise
data. Teams have to stitch together separate tools for general Q&A,
research, and internal-document search.

3. APPROACH
A lightweight LangChain-style orchestrator wraps three execution paths:
  • GENERAL — direct Groq Llama 3.3 70B answer.
  • WEB — DuckDuckGo search → ranked top-5 results → grounded synthesis.
  • RAG — local BAAI/bge-small-en-v1.5 embeddings → Chroma vector store →
    grounded synthesis with inline citations.
A separate, fast Llama-3.1-8B classifier acts as the router, returning a
single token (GENERAL/WEB/RAG) at temperature 0.

4. SUCCESS METRICS
  • <2.5s latency for GENERAL queries
  • <5s latency for WEB queries (search + synthesis)
  • <3s latency for RAG queries (k=3 retrieval + synthesis)
  • 100% structured-output compliance for routed answers
  • All citations resolvable back to a real source

5. TIMELINE (3 HOURS)
  • Hour 1 — Foundation, general chat, router
  • Hour 2 — Web search, RAG ingestion + retrieval
  • Hour 3 — Polish, demo dataset, multi-chat, README

6. TEAM
The hackathon team owns end-to-end delivery: architecture, frontend, backend,
prompt engineering, and demo preparation.
""".strip(),
    ),
]
