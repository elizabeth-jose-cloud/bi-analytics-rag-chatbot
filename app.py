"""
Enterprise BI & Data Analytics RAG Chatbot (Streamlit)

Uses:
- OpenAI `text-embedding-3-small` for embeddings
- FAISS for vector similarity search
- DeepSeek `deepseek-chat` for grounded question answering
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from dotenv import load_dotenv
import streamlit as st
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

load_dotenv()

# ---------------------------------------------------------------------------
# Hardcoded 3-Page Domain Document: Business Intelligence & Data Analytics
# ---------------------------------------------------------------------------
BI_DOCUMENT_PAGES = [
    {
        "page": 1,
        "section": "Enterprise Reporting & Administration",
        "content": """PAGE 1 — ENTERPRISE REPORTING & ADMINISTRATION

1.1 Semantic Layer & Report Certification Lifecycle
All enterprise dashboards and paginated reports must be built on top of a governed Semantic Model rather than raw ad-hoc SQL queries inside individual workbooks. Reports progress through three governance stages:
- Sandbox (Dev): Author-only visibility; scheduled refreshes are capped at 1 run per day.
- Promoted (UAT): Validated by a Business Analyst and Data Steward; available to departmental test groups.
- Certified (Production): Approved by the BI Center of Excellence (CoE). Certified reports carry a green verification badge, require documented metric definitions in the Data Catalog, and are backed by SLA-monitored dataset refreshes.

1.2 Workspace Roles & Row-Level Security (RLS)
Workspaces are organized by business domain (Finance, Supply Chain, Commercial, HR) and enforce four role tiers:
- Viewer: Read-only access to published reports and exports; cannot view underlying dataset schemas.
- Contributor: Can author and publish reports in Sandbox/Promoted workspaces, but cannot modify workspace permissions or gateway bindings.
- Member: Can promote content to UAT, configure scheduled refreshes, and manage RLS group mappings.
- Admin: Full tenant-level control over workspace deletion, capacity assignment, service principal access, and audit log exports.

Row-Level Security (RLS) is mandatory for all datasets containing PII, regional revenue, or margin data. RLS rules must be bound to Identity Provider (IdP) security groups (e.g., `BI_RLS_EMEA_FINANCE`) rather than individual user emails. Dynamic RLS uses the `USERPRINCIPALNAME()` filter against a `Dim_UserEntitlements` bridge table.

1.3 Scheduled Refresh Windows & Audit Logging
Production datasets on shared capacity are limited to 8 scheduled refreshes per 24 hours, whereas Dedicated Capacity (P-SKU / F-SKU) workspaces support up to 48 refreshes per day with a minimum interval of 15 minutes. Standard overnight batch refreshes run between 01:00 UTC and 05:00 UTC to avoid peak interactive query hours (08:00–18:00 local time).
All report views, CSV/PDF exports, permission changes, and dataset refreshes are recorded in the Tenant Audit Log for 365 days and streamed every 10 minutes to the central SIEM via the Activity Events feed.""",
    },
    {
        "page": 2,
        "section": "Troubleshooting & Performance Tuning",
        "content": """PAGE 2 — TROUBLESHOOTING & PERFORMANCE TUNING

2.1 Common Error Codes & Resolution Playbook
- BI-ERR-3021 (On-Premises Data Gateway Unreachable): Indicates the gateway cluster could not reach the source database or the gateway service is offline. Verify that at least two active nodes are online in the High-Availability Gateway Cluster, check outbound TCP port 443 and 9350–9354 connectivity, and confirm the service account password has not expired.
- BI-ERR-4012 (Interactive Query Timeout): Triggered when a visual query exceeds the 120-second interactive timeout limit. Common causes include missing composite indexes on the warehouse, high-cardinality cross-filtering, or broken query folding. Inspect the Query Diagnostics trace and push aggregations back to the SQL warehouse.
- BI-ERR-5008 (In-Memory Engine Memory Spill): Occurs when a single dataset refresh or DAX/MDX calculation exceeds the per-dataset memory quota (10 GB on standard nodes, 25 GB on high-memory nodes). Reduce model footprint by removing unused high-cardinality columns (such as transaction UUIDs or raw JSON blobs) and enabling incremental refresh.
- BI-ERR-4290 (Capacity Throttling / Overloaded CPU): Interactive queries are delayed because background refreshes consumed >85% of capacity CPU for more than 15 consecutive minutes. Stagger refresh schedules off the top of the hour (e.g., :07, :22, :37) and pause non-critical Sandbox refreshes.

2.2 Performance Tuning Best Practices
- Storage Mode Selection: Use Import (In-Memory) mode for sub-second dashboard responsiveness on datasets under 10 GB. Use DirectQuery only when sub-minute real-time freshness is required or datasets exceed memory limits. Hybrid (Composite) models can keep large fact tables in DirectQuery while caching dimension tables and pre-aggregated summary tables in memory.
- Query Folding: Ensure all Power Query / ETL transformations (filters, joins, group-bys) fold into native SQL statements sent to the source warehouse. Adding custom Python/R scripts or non-foldable regex steps early in the pipeline breaks folding and forces local row-by-row processing.
- Incremental Refresh & Partitioning: Configure incremental refresh on fact tables larger than 10 million rows—typically keeping a 5-year archive window and refreshing only the most recent 7 days of partitions.
- Star Schema & Cardinality: Flatten snowflake schemas into clean Star Schemas with integer surrogate keys. Keep report pages to at most 8 visuals per page and enable Query Cache Warming after each scheduled production refresh.""",
    },
    {
        "page": 3,
        "section": "REST API Integration",
        "content": """PAGE 3 — REST API INTEGRATION

3.1 Authentication, Base URL & Rate Limits
All programmatic administration, dataset orchestration, and report embedding operations use the BI Platform REST API v2:
- Base URL: `https://api.bi-analytics.internal/v2`
- Authentication: OAuth 2.0 Client Credentials flow using a registered Service Principal (`client_id` and `client_secret`) to obtain a short-lived Bearer JWT (valid for 60 minutes) from `/oauth2/token`. The Service Principal must be explicitly added as a Workspace Admin or Member; tenant-level read-only APIs require the `Tenant.Read.All` scope.
- Rate Limiting: API callers are limited to 120 requests per minute per Service Principal (and 200 requests per minute for read-only metadata endpoints). Exceeding the quota returns HTTP `429 Too Many Requests` with a `Retry-After` header in seconds. Clients must implement exponential backoff with jitter.

3.2 Key Endpoints & Pagination
- Trigger Dataset Refresh: `POST /workspaces/{workspaceId}/datasets/{datasetId}/refreshes`
  Body supports `{"notifyOption": "MailOnFailure", "type": "Full" | "Automatic"}`. Returns HTTP `202 Accepted` with a `Location` header to poll refresh status (`GET .../refreshes/{requestId}`).
- Export Report to PDF/PNG/PPTX: `POST /workspaces/{workspaceId}/reports/{reportId}/exportTo`
  Asynchronous operation returning an `exportId`. Poll `GET .../exports/{exportId}` until status is `Succeeded`, then download the binary file from `GET .../exports/{exportId}/file`.
- Manage Workspace Users: `POST /workspaces/{workspaceId}/users` and `DELETE /workspaces/{workspaceId}/users/{principalId}` to automate RBAC provisioning from CI/CD or Identity Governance tools.
- Pagination: List endpoints (such as `GET /workspaces` or `GET /admin/activityEvents`) use cursor-based pagination with query parameters `limit` (default 50, max 100) and `continuationToken`.

3.3 Webhooks & Payload Verification
The platform emits real-time webhook events (`dataset.refresh.completed`, `dataset.refresh.failed`, `report.certified`) to registered HTTPS endpoints. Every webhook request includes:
- `X-BI-Event-Id`: Unique idempotency UUID for deduplication.
- `X-BI-Timestamp`: Unix epoch timestamp; reject requests older than 300 seconds to prevent replay attacks.
- `X-BI-Signature`: HMAC-SHA256 hex digest computed over `"{timestamp}.{raw_body}"` using the shared webhook signing secret.""",
    },
]

SAMPLE_QUESTIONS = [
    "What is the difference between Sandbox, Promoted, and Certified reports?",
    "How do I troubleshoot error BI-ERR-4012 and BI-ERR-5008?",
    "What are the REST API rate limits and how does pagination work?",
    "How many scheduled refreshes are allowed per day on shared vs. dedicated capacity?",
    "How do I verify incoming webhook signatures?",
    "What is the company's policy on employee vacation days?",  # Out-of-scope test question
]


def get_secret(name: str) -> str:
    """Read a secret from environment variables (.env) or Streamlit Cloud st.secrets."""
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return ""


@st.cache_resource(show_spinner="Indexing 3-page BI documentation into FAISS...")
def build_vector_store(openai_api_key: str, chunk_size: int, chunk_overlap: int):
    """Split the 3-page BI document and index chunks in FAISS using text-embedding-3-small."""
    raw_docs = [
        Document(
            page_content=page["content"],
            metadata={"page": page["page"], "section": page["section"]},
        )
        for page in BI_DOCUMENT_PAGES
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=openai_api_key,
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, len(chunks)


def format_docs_with_citations(docs: list[Document]) -> str:
    """Format retrieved chunks with explicit Page and Section labels."""
    formatted = []
    for i, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page", "?")
        section = doc.metadata.get("section", "Unknown")
        formatted.append(
            f"[Source {i} | Page {page} - {section}]\n{doc.page_content.strip()}"
        )
    return "\n\n---\n\n".join(formatted)


def ask_rag(
    question: str,
    vectorstore: FAISS,
    deepseek_api_key: str,
    top_k: int = 4,
    temperature: float = 0.0,
) -> tuple[str, list[Document]]:
    """Retrieve top-k chunks from FAISS and generate a strictly grounded answer with deepseek-chat."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    retrieved_docs = retriever.invoke(question)
    context_text = format_docs_with_citations(retrieved_docs)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an Enterprise Business Intelligence & Data Analytics Assistant.
Answer the user's question using ONLY the provided context from the 3-page BI documentation.

Rules:
1. Be concise, accurate, and structured (use bullet points where helpful).
2. Cite the page number(s) (e.g., Page 1, Page 2, Page 3) when stating facts.
3. Do NOT use outside knowledge or extrapolate beyond what is written in the context.
4. If the answer is not present in the context, reply exactly:
   "I cannot find this in the provided Business Intelligence documentation." """,
            ),
            (
                "human",
                "CONTEXT:\n{context}\n\nQUESTION: {question}",
            ),
        ]
    )

    llm = ChatDeepSeek(
        model="deepseek-chat",
        temperature=temperature,
        max_tokens=800,
        api_key=deepseek_api_key,
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context_text, "question": question})
    return answer.strip(), retrieved_docs


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Enterprise BI & Analytics RAG Assistant",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Enterprise BI & Data Analytics RAG Chatbot")
st.caption(
    "Powered by **OpenAI `text-embedding-3-small`** · **FAISS** · **DeepSeek `deepseek-chat`** | "
    "Sub-domains: Enterprise Reporting, Administration, Troubleshooting, Performance Tuning & REST API Integration"
)

# Resolve API keys from .env / environment or Streamlit Secrets
openai_key = get_secret("OPENAI_API_KEY")
deepseek_key = get_secret("DEEPSEEK_API_KEY")

with st.sidebar:
    st.header("Configuration")
    st.markdown("**Models**")
    st.code("Embeddings: text-embedding-3-small\nLLM:        deepseek-chat\nVector DB:  FAISS (in-memory)", language="text")

    if not openai_key:
        openai_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
    else:
        st.success("OPENAI_API_KEY loaded", icon="✅")

    if not deepseek_key:
        deepseek_key = st.text_input("DeepSeek API Key", type="password", placeholder="sk-...")
    else:
        st.success("DEEPSEEK_API_KEY loaded", icon="✅")

    st.divider()
    st.markdown("**Retrieval Settings**")
    top_k = st.slider("Top-K Chunks to Retrieve", min_value=1, max_value=8, value=4)
    chunk_size = st.select_slider("Chunk Size (chars)", options=[400, 550, 700, 900], value=700)
    chunk_overlap = st.select_slider("Chunk Overlap (chars)", options=[0, 60, 120, 180], value=120)

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("**Sample Questions**")
    for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
        if st.button(sample_q, key=f"sample_{idx}", use_container_width=True):
            st.session_state.pending_question = sample_q

if not openai_key or not deepseek_key:
    st.warning(
        "Please provide both `OPENAI_API_KEY` (for `text-embedding-3-small`) and "
        "`DEEPSEEK_API_KEY` (for `deepseek-chat`) in `.env`, Streamlit Secrets, or the sidebar."
    )
    st.stop()

# Build / fetch cached FAISS index
vectorstore, total_chunks = build_vector_store(openai_key, chunk_size, chunk_overlap)

tab_chat, tab_doc = st.tabs(["💬 Chat & Verify Grounding", "📄 View 3-Page Source Document"])

with tab_doc:
    st.subheader("Source Document (3 Pages — Hardcoded Knowledge Base)")
    st.info(
        f"Indexed into **{total_chunks} chunks** (`chunk_size={chunk_size}`, `chunk_overlap={chunk_overlap}`). "
        "Use this tab to verify that every chatbot answer is grounded in the text below."
    )
    for page in BI_DOCUMENT_PAGES:
        with st.expander(f"Page {page['page']}: {page['section']}", expanded=True):
            st.markdown(f"```text\n{page['content']}\n```")

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render conversation history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander(f"🔍 View Retrieved Context ({len(msg['sources'])} chunks)"):
                    for i, src in enumerate(msg["sources"], start=1):
                        st.markdown(f"**Chunk {i} — Page {src['page']} ({src['section']})**")
                        st.caption(src["content"])

    # Handle chat input or sidebar sample question click
    user_input = st.chat_input(
        "Ask about Enterprise Reporting, Admin, Troubleshooting, Performance Tuning, or REST APIs..."
    )
    if "pending_question" in st.session_state and st.session_state.pending_question:
        user_input = st.session_state.pop("pending_question")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Searching FAISS index and querying deepseek-chat..."):
                answer, retrieved_docs = ask_rag(
                    question=user_input,
                    vectorstore=vectorstore,
                    deepseek_api_key=deepseek_key,
                    top_k=top_k,
                )
            st.markdown(answer)

            sources_payload = [
                {
                    "page": d.metadata.get("page", "?"),
                    "section": d.metadata.get("section", "Unknown"),
                    "content": d.page_content.strip(),
                }
                for d in retrieved_docs
            ]
            with st.expander(f"🔍 View Retrieved Context ({len(sources_payload)} chunks)"):
                for i, src in enumerate(sources_payload, start=1):
                    st.markdown(f"**Chunk {i} — Page {src['page']} ({src['section']})**")
                    st.caption(src["content"])

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources_payload,
            }
        )
