# chatapp/llm_pipeline.py
import os
import threading
from typing import Dict, Optional, List
from dataclasses import dataclass

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.agents import Tool, initialize_agent
from langchain.memory import ConversationBufferMemory
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader

# ---- Config ----
PDF_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "pdfs")
INDEX_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "faiss_index")

LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

# ---- Globals ----
_vectorstore: Optional[FAISS] = None
_retriever = None
_memories: Dict[str, ConversationBufferMemory] = {}
_lock = threading.Lock()


# ---- Build / load vector index (RAG over your PDFs) ----
def build_or_load_index(force_rebuild: bool = False):
    global _vectorstore, _retriever

    # If already loaded and not forcing rebuild, return
    if _vectorstore is not None and not force_rebuild:
        return _vectorstore

    # Load PDFs
    loader = PyPDFDirectoryLoader(PDF_DIR)
    docs = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = splitter.split_documents(docs)

    # Embeddings
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    # If index exists and not forcing rebuild → load
    if not force_rebuild and os.path.isdir(INDEX_DIR):
        print("📂 Loading existing FAISS index...")
        _vectorstore = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
    else:
        print("📑 Rebuilding FAISS index...")
        _vectorstore = FAISS.from_documents(split_docs, embeddings)
        _vectorstore.save_local(INDEX_DIR)

    _retriever = _vectorstore.as_retriever(search_kwargs={"k": 4})
    return _vectorstore


# ---- Simple safe calculator ----
import ast, operator as op
OPS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
    ast.Pow: op.pow, ast.Mod: op.mod, ast.USub: op.neg, ast.FloorDiv: op.floordiv
}
def _eval_ast(node):
    if isinstance(node, ast.Num):          # number
        return node.n
    if isinstance(node, ast.UnaryOp):      # -x
        return OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.BinOp):        # x + y
        return OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    raise ValueError("Unsupported expression")
def safe_calculate(expr: str) -> str:
    tree = ast.parse(expr, mode="eval")
    return str(_eval_ast(tree.body))


# ---- Tools ----
def retrieve_from_pdfs(query: str) -> str:
    """Returns the most relevant text chunks from the indexed PDFs."""
    with _lock:
        if _retriever is None:
            build_or_load_index()

    docs = _retriever.get_relevant_documents(query)
    joined = "\n\n".join([d.page_content[:800] for d in docs])
    return joined if joined else "No relevant passages found."


def make_tools() -> List[Tool]:
    return [
        Tool(
            name="Calculator",
            func=safe_calculate,
            description="Do math on numeric expressions. Input example: '25*12+300'."
        ),
        Tool(
            name="PDF_Retriever",
            func=retrieve_from_pdfs,
            description="Look up facts from the user's PDFs. Use for questions that need source content."
        ),
    ]


# ---- Memory per conversation ----
def get_memory(conv_id: str) -> ConversationBufferMemory:
    with _lock:
        memory = _memories.get(conv_id)
        if memory is None:
            memory = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True
            )
            _memories[conv_id] = memory
        return memory


# ---- Agent ----
def make_agent(memory: ConversationBufferMemory):
    llm = ChatOllama(model=LLM_MODEL)  # local LLM via Ollama
    tools = make_tools()

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent="conversational-react-description",
        memory=memory,
        verbose=True,
        handle_parsing_errors=True,
    )
    return agent


# ---- Public entry point ----
def ask_agent(conversation_id: str, user_message: str) -> str:
    with _lock:
        if _retriever is None:
            build_or_load_index()

    memory = get_memory(conversation_id)
    agent = make_agent(memory)
    return agent.run(user_message)


def reindex_all():
    """Force rebuild FAISS index from PDFs in the 'pdfs/' folder."""
    build_or_load_index(force_rebuild=True)
    return "✅ Index rebuilt successfully"
