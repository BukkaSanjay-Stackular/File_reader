"""
LangGraph File Agent — powered by Ollama (qwen3:4b)
Capabilities:
  1. List folders and files in any directory
  2. Search files by name or keyword
  3. Read & summarize text files
  4. Read & summarize PDF files (using pypdf)

Run:  python agent.py
Deps: pip install -r requirements.txt
"""

import os
from pathlib import Path
from typing import Annotated

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

# ─── LLM ──────────────────────────────────────────────────────────────────────
llm = ChatOllama(model="gemma4:e4b", temperature=0)

# ─── HELPERS ──────────────────────────────────────────────────────────────────
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv",
             ".cache", "dist", "build", "$RECYCLE.BIN", "System Volume Information"}

def resolve_path(path: str) -> Path:
    """Expand ~ and env vars, resolve to absolute path."""
    return Path(os.path.expandvars(path)).expanduser().resolve()


# ─── TOOLS ────────────────────────────────────────────────────────────────────

@tool
def list_directory(path: str) -> str:
    """
    List all files and subfolders inside a directory.
    Use this whenever the user asks what is inside a folder.
    Args:
        path: Full directory path, e.g. 'C:\\Users\\Lenovo\\Documents'
              or 'C:\\Users\\Lenovo\\Downloads'. Always pass a full path.
    """
    try:
        target = resolve_path(path)
        if not target.exists():
            return f"Error: '{path}' does not exist."
        if not target.is_dir():
            return f"Error: '{path}' is a file. Use read_file or read_pdf to read it."

        entries = sorted(target.iterdir(), key=lambda e: (e.is_file(), e.name.lower()))
        if not entries:
            return f"📁 {target}\n(empty folder)"

        lines = [f"📁 {target}\n"]
        folders, files = [], []
        for e in entries:
            try:
                if e.is_dir():
                    folders.append(f"  📂 {e.name}/")
                else:
                    size = e.stat().st_size
                    size_str = (f"{size} B" if size < 1024
                                else f"{size/1024:.1f} KB" if size < 1_000_000
                                else f"{size/1_000_000:.1f} MB")
                    files.append(f"  📄 {e.name}  ({size_str})")
            except (PermissionError, OSError):
                pass

        if folders:
            lines.append(f"Folders ({len(folders)}):")
            lines.extend(folders[:50])
        if files:
            lines.append(f"\nFiles ({len(files)}):")
            lines.extend(files[:100])
        if len(entries) > 100:
            lines.append(f"\n  ... and {len(entries) - 100} more items")

        return "\n".join(lines)
    except Exception as e:
        return f"Error listing directory: {e}"


@tool
def search_files(query: str, path: str, file_type: str = "") -> str:
    """
    Search for files by name, or search inside file contents for a keyword.
    Args:
        query     : Filename pattern or keyword to search for.
        path      : Full directory path to search in, e.g. 'C:\\Users\\Lenovo\\Documents'.
        file_type : Optional extension filter, e.g. '.pdf', '.py', '.txt'.
    """
    try:
        root = resolve_path(path)
        if not root.exists():
            return f"Error: Path '{path}' does not exist."
        if not root.is_dir():
            return f"Error: '{path}' is not a directory."

        name_hits, content_hits = [], []

        for dirpath, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for fname in files:
                if file_type and not fname.lower().endswith(file_type.lower()):
                    continue
                fpath = Path(dirpath) / fname

                if query.lower() in fname.lower():
                    name_hits.append(str(fpath))
                    continue

                suffix = fpath.suffix.lower()
                text_exts = {".txt", ".md", ".py", ".js", ".ts", ".json",
                             ".yaml", ".yml", ".csv", ".html", ".xml",
                             ".ini", ".cfg", ".log", ".bat", ".sh"}
                if suffix in text_exts:
                    try:
                        if fpath.stat().st_size < 2_000_000:
                            text = fpath.read_text(errors="ignore")
                            if query.lower() in text.lower():
                                for lineno, line in enumerate(text.splitlines(), 1):
                                    if query.lower() in line.lower():
                                        content_hits.append(
                                            f"{fpath}:{lineno}  →  {line.strip()[:120]}"
                                        )
                                        break
                    except (PermissionError, OSError):
                        pass

        out = []
        if name_hits:
            out.append(f"📄 Files matching name '{query}' ({len(name_hits)} found):")
            out.extend(f"  {h}" for h in name_hits[:40])
        if content_hits:
            out.append(f"\n🔍 Files containing '{query}' in content ({len(content_hits)} found):")
            out.extend(f"  {h}" for h in content_hits[:30])
        if not out:
            return f"No files found for '{query}' under {root}."
        return "\n".join(out)

    except Exception as e:
        return f"Error during search: {e}"


@tool
def read_file(path: str, max_lines: int = 300) -> str:
    """
    Read the contents of a plain text file (.txt, .py, .md, .json, .csv, etc).
    For PDF files use read_pdf instead.
    Args:
        path      : Full path to the file, e.g. 'C:\\Users\\Lenovo\\Documents\\notes.txt'
        max_lines : Max lines to return (default 300).
    """
    try:
        fpath = resolve_path(path)
        if not fpath.exists():
            return f"Error: '{path}' not found. Use search_files to locate the exact path first."
        if not fpath.is_file():
            return f"Error: '{fpath}' is a folder. Use list_directory to browse it."
        if fpath.suffix.lower() == ".pdf":
            return "This is a PDF. Use the read_pdf tool instead."
        if fpath.stat().st_size > 5_000_000:
            return "File is too large (>5 MB). Use search_files to find specific content inside it."

        content = fpath.read_text(errors="ignore")
        lines = content.splitlines()
        total = len(lines)

        if total > max_lines:
            half = max_lines // 2
            lines = (
                lines[:half]
                + [f"\n... [{total - max_lines} lines omitted] ...\n"]
                + lines[-half:]
            )
            content = "\n".join(lines)

        return f"📄 {fpath}  ({total} lines)\n\n{content}"

    except Exception as e:
        return f"Error reading file: {e}"


@tool
def read_pdf(path: str, max_pages: int = 10) -> str:
    """
    Extract and read text from a PDF file. Use this for any .pdf file.
    Args:
        path      : Full path to the PDF, e.g. 'C:\\Users\\Lenovo\\Downloads\\resume.pdf'
        max_pages : Maximum pages to read (default 10).
    """
    try:
        fpath = resolve_path(path)
        if not fpath.exists():
            return f"Error: '{path}' not found. Use search_files with file_type='.pdf' to locate it."
        if not fpath.is_file():
            return f"Error: '{fpath}' is a folder."

        try:
            from pypdf import PdfReader
        except ImportError:
            return "pypdf is not installed. Run: pip install pypdf"

        reader = PdfReader(str(fpath))
        total_pages = len(reader.pages)
        pages_to_read = min(total_pages, max_pages)

        extracted = []
        for i in range(pages_to_read):
            page_text = (reader.pages[i].extract_text() or "").strip()
            if page_text:
                extracted.append(f"--- Page {i+1} ---\n{page_text}")

        if not extracted:
            return (f"⚠️ No text found in '{fpath.name}' ({total_pages} pages). "
                    f"This PDF is likely scanned (image-only) with no selectable text.")

        header = f"📄 {fpath.name}  ({total_pages} pages"
        if total_pages > max_pages:
            header += f", showing first {max_pages}"
        header += ")\n\n"

        return header + "\n\n".join(extracted)

    except Exception as e:
        return f"Error reading PDF: {e}"


# ─── SYSTEM PROMPT — built at startup with REAL paths ─────────────────────────
def build_system_prompt() -> str:
    home      = Path.home().resolve()
    known = {}
    for label, rel in [("Documents", "Documents"), ("Downloads", "Downloads"),
                       ("Desktop", "Desktop"), ("Pictures", "Pictures"),
                       ("Music", "Music"), ("Videos", "Videos")]:
        p = home / rel
        if p.exists():
            known[label] = str(p)

    path_lines = "\n".join(f"  - {k}: {v}" for k, v in known.items())

    return f"""You are a helpful local file assistant on this Windows laptop.

== THIS MACHINE'S REAL FOLDER PATHS ==
  - Home: {home}
{path_lines}

IMPORTANT: When the user says "Documents", "Downloads", "Desktop", etc.,
use the EXACT paths listed above. Do NOT use ~ or guess. Do NOT say
"I couldn't find it" — just call list_directory with the correct path above.

== YOUR 4 TOOLS ==
1. list_directory(path)  — list everything inside a folder
2. search_files(query, path, file_type)  — find files by name or keyword
3. read_file(path)  — read a text file (.txt .py .md .json .csv etc)
4. read_pdf(path)   — read and extract text from a .pdf file

== DECISION RULES ==
- User says "what's in Documents / Downloads / Desktop / any folder"
  → call list_directory with the EXACT full path from above
- User says "find / search for X" → call search_files
- User names a .pdf file → call read_pdf with full path
- User names any other file → call read_file with full path
- User gives only a filename with no folder → call search_files first to find it, then read it
- NEVER say you can't find a folder — just call the tool with the real path

== RESPONSE STYLE ==
- After every tool call, give a clear, friendly answer.
- Resumes: list candidate name, skills, experience, education.
- Admit cards: list exam name, roll number, date, centre.
- Certificates: list what it certifies, issuer, and date.
- Folder listings: count folders and files, list them clearly.
"""

# ─── STATE ────────────────────────────────────────────────────────────────────
class State(TypedDict):
    messages: Annotated[list, add_messages]


# ─── BIND TOOLS ───────────────────────────────────────────────────────────────
tools      = [list_directory, search_files, read_file, read_pdf]
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = build_system_prompt()   # built once at startup with real paths

# ─── NODES ────────────────────────────────────────────────────────────────────
def agent_node(state: State):
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools)

# ─── GRAPH ────────────────────────────────────────────────────────────────────
builder = StateGraph(State)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")
app = builder.compile()

# ─── CLI LOOP ─────────────────────────────────────────────────────────────────
def main():
    print()
    print("═" * 60)
    print("  🦞 File Agent  —  qwen3:4b via Ollama")
    print(f"  Home: {Path.home()}")
    print("  Ask me about files & folders on your laptop.")
    print("  Type 'exit' to quit.")
    print("═" * 60)
    print()

    history = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "bye"}:
            print("Agent: Bye! 👋")
            break

        history.append(HumanMessage(content=user_input))
        result = app.invoke({"messages": history})
        history = result["messages"]

        reply = history[-1].content
        print(f"\nAgent: {reply}\n")


if __name__ == "__main__":
    main()