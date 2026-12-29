#!/usr/bin/env python3
"""
Query a LangChain FAISS index using the GitHub Copilot SDK with optional interactive chat mode.
"""

import argparse
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from copilot_chat_model import ChatCopilot, shutdown_copilot
from embeddings_onnx import get_embeddings
from bm25_rerank_retriever import build_bm25_rerank_retriever
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain


load_dotenv()

CONTEXTUALIZE_SYSTEM_PROMPT = (
    "Data la cronologia della chat e l'ultima domanda dell'utente, "
    "riformula la domanda in una query autonoma adatta al retrieval, "
    "mantenendo la lingua e i riferimenti (es. numeri di issue) originali. "
    "Non rispondere alla domanda e non aggiungere informazioni non presenti nella conversazione."
)

QA_SYSTEM_PROMPT = """Rispondi alle domande dell'utente usando come uniche fonti i documenti retrieved riportati nel contesto.
Non consultare altri file, il JSON sorgente, repository, strumenti esterni o conoscenze pregresse.
- Rispondi solo alla domanda, senza aggiungere riepiloghi o commenti non richiesti.
- Ogni affermazione fattuale deve essere supportata dai documenti retrieved. Non inventare, dedurre o integrare informazioni mancanti.
- Cita sempre le fonti per le affermazioni, preferendo il link alla issue riportato nei documenti. Mantieni il numero della issue; se il documento non contiene un link, cita `#<iid>` senza costruirne uno.
- Se i documenti retrieved non contengono l'informazione richiesta, dichiaralo chiaramente e non formulare ipotesi.

Contesto:
{context}"""


def build_chain(index_path: str, model: str, top_k: int, candidates_k: int = 30,
                rerank: bool = True):
    embeddings = get_embeddings()

    vectorstore = FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    if rerank:
        retriever = build_bm25_rerank_retriever(
            vectorstore,
            top_k=top_k,
            candidates_k=max(candidates_k, top_k),
        )
    else:
        retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})

    llm = ChatCopilot(model=model, timeout=300)

    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                CONTEXTUALIZE_SYSTEM_PROMPT,
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    history_aware_retriever = create_history_aware_retriever(
        llm,
        retriever,
        contextualize_q_prompt,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                QA_SYSTEM_PROMPT,
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    document_prompt = PromptTemplate.from_template(
        "Source: {source}\n"
        "Section: {header_path}\n"
        "Content:\n{page_content}"
    )

    qa_chain = create_stuff_documents_chain(llm, prompt, document_prompt=document_prompt)
    return create_retrieval_chain(history_aware_retriever, qa_chain)


def run_chat_mode(chain):
    history: list[HumanMessage | AIMessage] = []

    print("\nRAG Chat Interface (type 'exit' to quit, 'reset' to clear history)")
    print("The chat maintains context from previous questions.\n")

    while True:
        query = input("\n==================================================================\n>: ").strip()

        if query.lower() in {"exit", "quit", "q"}:
            break

        if query.lower() == "reset":
            history.clear()
            print("✓ Conversation history cleared.")
            continue

        if not query:
            continue

        response = chain.invoke({"input": query, "chat_history": history[-16:]})
        answer = response.get("answer", "")

        print(f"\n---------------------------------------------------------------------\n{answer}")
        history.append(HumanMessage(content=query))
        history.append(AIMessage(content=answer))


def main():
    parser = argparse.ArgumentParser(
        description="Query a LangChain FAISS index with optional chat mode",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-i",
        "--index-path",
        default="faiss_index",
        help="Path to the saved FAISS index directory (default: faiss_index)",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=6,
        help="Number of chunks passed to the LLM after re-ranking (default: 6)",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=30,
        help="Candidates fetched from FAISS and re-ranked with BM25 (default: 30)",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Disable BM25 re-ranking and use plain FAISS retrieval",
    )
    parser.add_argument(
        "--model",
        default="auto",
        help="Copilot model id to use, e.g. auto, claude-haiku-4.5 (default: auto)",
    )

    args = parser.parse_args()

    if not Path(args.index_path).exists():
        raise FileNotFoundError(
            f"Index path '{args.index_path}' not found. "
            "Create it first using create_index_lang_chain.py"
        )

    print(f"Loading FAISS index from ./{args.index_path}...")
    chain = build_chain(
        index_path=args.index_path,
        model=args.model,
        top_k=args.top_k,
        candidates_k=args.candidates,
        rerank=not args.no_rerank,
    )

    try:
        run_chat_mode(chain)
    finally:
        shutdown_copilot()
if __name__ == "__main__":
    main()
