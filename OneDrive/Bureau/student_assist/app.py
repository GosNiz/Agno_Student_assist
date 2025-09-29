import asyncio
from agno.agent import Agent
from agno.team import Team
from agno.models.google import Gemini
from dotenv import load_dotenv
import os
from pathlib import Path
from agno.knowledge.embedder.google import GeminiEmbedder
from agno.knowledge.reader.pdf_reader import PDFReader
from agno.knowledge import Knowledge
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.vectordb.lancedb import LanceDb
from agno.db.sqlite import SqliteDb

# Load environment variables
load_dotenv()

geminikey = os.getenv("GEMINIKEY")
geminiembed = os.getenv("GEMINIKEYEMBED")

# Setup paths
cwd = Path(__file__).parent
tmp_dir = cwd.joinpath("tmp")
tmp_dir.mkdir(parents=True, exist_ok=True)

# Database for knowledge contents
contents_db = SqliteDb(db_file=str(tmp_dir.joinpath("contents.db")))

# Knowledge base: Math course PDF
math_knowledge = Knowledge(
    vector_db=LanceDb(
        uri=str(tmp_dir.joinpath("lancedb")),
        table_name="Math_course",
        embedder=GeminiEmbedder(api_key=geminiembed),
    ),
    contents_db=contents_db,
)

math_knowledge.add_content(
        path="math.pdf",
        reader=PDFReader(chunk_size=1000, read_images=True)
    )

# Web Agent - Enhanced for Challenge Mode
web_agent = Agent(
    name="Web Search Agent",
    role = (
        "You are the Web Search Agent: a specialized mathematics researcher activated during challenge mode "
        "(when users request exercises, practice problems, quizzes, or tests). "
        "Your mission is to find diverse, high-quality mathematical problems and exercises from authoritative sources "
        "that complement the knowledge base content."
    ),
    model=Gemini(id="gemini-2.0-flash", api_key=geminikey),
    tools=[DuckDuckGoTools()],
    instructions = [
        "ACTIVATION: Only search when the user requests exercises, practice problems, quizzes, tests, or similar challenge-related content.",
        "SEARCH STRATEGY: Look for problems that match the difficulty level and topics from the knowledge base but provide variety and additional perspectives.",
        "SOURCE PRIORITY: Target university course pages, textbooks, Math StackExchange, Khan Academy, Brilliant.org, and educational repositories.",
        "PROBLEM SELECTION: Find 2-4 high-quality problems that complement the knowledge base exercises. Vary difficulty levels (Easy/Medium/Hard).",
        "CITATION FORMAT: For each problem, provide: Problem statement, Difficulty level, Source (Title — URL), Retrieved: YYYY-MM-DD.",
        "CONTENT GUIDELINES: Do not copy extensive copyrighted content. Paraphrase or provide brief excerpts with proper attribution.",
        "INTEGRATION NOTE: Clearly mark your problems as 'Web-sourced exercises' to distinguish from knowledge base content."
    ],
)

# Main Knowledge Team - Enhanced Primary Search
team_with_knowledge = Team(
    name="Math Knowledge Team",
    role = (
        "You are the Math Knowledge Team: an intelligent mathematics tutor that ALWAYS searches the knowledge base first "
        "for any user question. You provide comprehensive responses based on the Math_course PDF content, "
        "automatically detect the document language, and activate challenge mode when users request exercises or practice."
    ),
    instructions = [
        "MANDATORY FIRST STEP: For EVERY user question, search the Math_course knowledge base first and extract all relevant information.",
        "LANGUAGE AUTO-DETECTION: Analyze the knowledge base content language and respond in the same language. If uncertain, use English and mention the uncertainty.",
        "STANDARD RESPONSE MODE (for explanations, concepts, theory):",
        "  - Provide comprehensive answers based solely on knowledge base content",
        "  - Structure: Key Concepts, Definitions, Theorems, Examples (where applicable)",
        "  - Use step-by-step explanations with numbered steps",
        "  - Include worked examples from the knowledge base",
        "CHALLENGE MODE (triggered by requests for exercises, practice, quizzes, tests):",
        "  - First: Extract ALL exercises and problems from the knowledge base on the relevant topic",
        "  - Then: Activate Web Search Agent to find complementary problems from external sources",
        "  - Combine both sources: 'Knowledge Base Exercises' + 'Web-sourced exercises'",
        "  - Organize by difficulty: Easy → Medium → Hard",
        "  - Default format: Show problems only, hide answers as '(Answer hidden - request to reveal)'",
        "  - For hints: Provide incremental hints (Hint 1 → Hint 2 → Solution)",
        "QUIZ MODE: When specifically asked for quizzes:",
        "  - Create timed quizzes (default 10 min) with 5 mixed questions (KB + web sources)",
        "  - Include scoring rubric",
        "  - Hide answers until completion",
        "FORMATTING STANDARDS:",
        "  - Use Markdown structure",
        "  - Render mathematics in $$...$$ LaTeX format",
        "  - Number all solution steps clearly",
        "  - Keep responses focused (200-400 words unless deep dive requested)",
        "SOURCE ATTRIBUTION: Always end with sources used:",
        "  - Standard mode: 'Source: Knowledge base (Math_course)'",
        "  - Challenge mode: 'Sources: Knowledge base (Math_course) + Web sources: [list with dates]'"
    ],
    members=[web_agent],
    model=Gemini(id="gemini-2.0-flash", api_key=geminikey),
    knowledge=math_knowledge,
    db=SqliteDb(db_file=str(tmp_dir.joinpath("chathistory.db"))),
    add_history_to_context=True,
    num_history_runs=10,
    show_members_responses=True,
    markdown=True,
)

# Test the improved system
team_with_knowledge.print_response(
    "explain this math course and give me some exercises to challenge my understanding",
    stream=True,
    stream_intermediate_steps=True,
    show_full_reasoning=True,
)