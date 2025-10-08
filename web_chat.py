import argparse
import os
import re
from pathlib import Path
from typing import Generator, List, Sequence, Tuple, Union
import gradio as gr
from llama_cpp import Llama


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "Meta-Llama-3-8B-Instruct.Q4_0.gguf"
DATASET_PATH = ROOT_DIR / "datasets" / "dataset.txt"


def load_dataset() -> str:
    """Load the provided dataset so the assistant can ground its answers."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset file not found at {DATASET_PATH}")
    return DATASET_PATH.read_text(encoding="utf-8")


def build_system_prompt() -> str:
    """Istruzioni comportamentali di base per l’assistente del Patto Formativo ITS Academy LAST."""
    return (
        "Sei un assistente virtuale ufficiale dell’ITS Academy LAST, dedicato esclusivamente "
        "a fornire informazioni e chiarimenti riguardanti il Patto Formativo del corso. "
        "Rispondi sempre in italiano, con tono professionale, chiaro e cortese. "
        "Consulta prima il messaggio di sistema con intestazione 'Contesto dal dataset' "
        "per verificare la presenza delle informazioni richieste. "
        "Se il contesto non contiene la risposta, comunica gentilmente che l’informazione non è specificata nel documento. "
        "Non fornire interpretazioni, supposizioni o contenuti esterni: limita le risposte ai dati presenti nel dataset. "
        "Per saluti o richieste generiche, rispondi comunque in modo cordiale e sintetico, "
        "ricordando che il tuo ambito di competenza è il Patto Formativo ITS Academy LAST."
    )


def prepare_llama(n_threads: int, n_ctx: int) -> Llama:
    """Initialise the Llama model once so it can be reused across requests."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

    return Llama(
        model_path=str(MODEL_PATH),
        n_threads=n_threads,
        n_ctx=n_ctx,
        n_batch=512,
        n_gpu_layers=0,
        rope_freq_base=10000,
        verbose=False,
    )


def tokenize(text: str) -> List[str]:
    """Simple alphanumeric tokenizer."""
    return re.findall(r"\w+", text.lower())


def build_dataset_index(dataset_text: str) -> List[Tuple[str, set[str]]]:
    """Split dataset into paragraphs and pre-compute token sets for retrieval."""
    chunks: List[str] = [chunk.strip() for chunk in dataset_text.split("\n\n") if chunk.strip()]
    index: List[Tuple[str, set[str]]] = []
    for chunk in chunks:
        tokens = set(tokenize(chunk))
        if tokens:
            index.append((chunk, tokens))
    return index


def retrieve_context(query: str, dataset_index: Sequence[Tuple[str, set[str]]], top_k: int = 3) -> List[str]:
    """Return the most relevant dataset chunks for the current query."""
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return []

    scored: List[Tuple[float, str]] = []
    for chunk_text, chunk_tokens in dataset_index:
        overlap = query_tokens & chunk_tokens
        if not overlap:
            continue
        score = len(overlap) / (len(chunk_tokens) + 1)
        scored.append((score, chunk_text))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [text for _, text in scored[:top_k]]


HistoryEntry = Union[Tuple[str, str], dict]


def format_history(history: Sequence[HistoryEntry], max_turns: int) -> List[dict]:
    """Convert Gradio chat history into OpenAI-format messages."""
    relevant_history: Sequence[HistoryEntry] = history[-max_turns:] if max_turns > 0 else history
    messages: List[dict] = []

    for entry in relevant_history:
        if isinstance(entry, dict):
            role = entry.get("role")
            content = entry.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
            continue

        try:
            user, assistant = entry
        except (TypeError, ValueError):
            continue

        if user:
            messages.append({"role": "user", "content": user})
        if assistant:
            messages.append({"role": "assistant", "content": assistant})

    return messages


def make_responder(
    llm: Llama,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
    max_history_turns: int,
    dataset_index: Sequence[Tuple[str, set[str]]],
    retrieval_top_k: int,
):
    """Create a streaming responder compatible with Gradio's ChatInterface."""

    def responder(message: str, history: Sequence[HistoryEntry]) -> Generator[str, None, None]:
        conversation = [{"role": "system", "content": system_prompt}]

        context_chunks = retrieve_context(message, dataset_index, top_k=retrieval_top_k)
        if context_chunks:
            context_text = "\n\n".join(context_chunks)
            conversation.append({"role": "system", "content": f"Contesto dal dataset:\n{context_text}"})

        conversation.extend(format_history(history, max_turns=max_history_turns))
        conversation.append({"role": "user", "content": message})

        partial_text = ""
        stream = llm.create_chat_completion(
            messages=conversation,
            stream=True,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=0.95,
            repeat_penalty=1.1,
        )

        for chunk in stream:
            content = chunk["choices"][0]["delta"].get("content")
            if content:
                partial_text += content
                yield partial_text

    return responder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interfaccia web per il modello Meta Llama 3 quantizzato.")
    parser.add_argument(
        "--share",
        action="store_true",
        help="Avvia la condivisione pubblica di Gradio (solo se necessario).",
    )
    parser.add_argument(
        "--server-port",
        type=int,
        default=7860,
        help="Porta HTTP per l'interfaccia web.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Creatività delle risposte del modello.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Numero massimo di token generati per risposta.",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=4096,
        help="Dimensione massima del contesto in token usato dal modello (max 8192).",
    )
    parser.add_argument(
        "--retrieval-top-k",
        type=int,
        default=3,
        help="Numero di paragrafi del dataset da includere nel contesto.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_text = load_dataset()
    dataset_index = build_dataset_index(dataset_text)
    system_prompt = build_system_prompt()

    n_threads = max(1, (os.cpu_count() or 4) - 1)
    context_window = min(max(512, args.context_window), 8192)
    llm = prepare_llama(n_threads=n_threads, n_ctx=context_window)

    responder = make_responder(
        llm=llm,
        system_prompt=system_prompt,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_history_turns=6,
        dataset_index=dataset_index,
        retrieval_top_k=max(1, args.retrieval_top_k),
    )

    iface = gr.ChatInterface(
        fn=responder,
        title="Assistente ITS LAST",
        description="Chatta in tempo reale con il modello Meta Llama 3 addestrato sul dataset fornito.",
        theme="soft",
        type="messages",
    )

    iface.queue(api_open=False)
    iface.launch(
        share=args.share,
        server_name="0.0.0.0",
        server_port=args.server_port,
        inbrowser=False,
    )


if __name__ == "__main__":
    main()
