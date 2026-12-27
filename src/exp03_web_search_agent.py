
"""
R2 IA - Local AI Agent
Llama 3.1 8B + Tavily Web Search + Persistent Memory

Run: python src\exp03_web_search_agent.py
Exit: /bye
Memory: remember: your note
"""

import datetime
import json
import os
import pathlib
import re
import requests
import ollama


# ============================================================
# CONFIGURATION
# ============================================================

MODEL = "llama3.1:8b"
OPTIONS = {"temperature": 0.3}

MEMORY_FILE = pathlib.Path(__file__).with_name("memory.md")
MAX_SEARCHES = 3

TAVILY_URL = "https://api.tavily.com/search"


# ============================================================
# MEMORY
# ============================================================

def load_memory():
    try:
        if MEMORY_FILE.exists():
            return MEMORY_FILE.read_text(encoding="utf-8").strip()
    except OSError as e:
        print(f"[memory] Read error: {e}")

    return ""


def save_memory(note):
    today = datetime.date.today().isoformat()

    try:
        with MEMORY_FILE.open("a", encoding="utf-8") as f:
            f.write(f"\n- [{today}] {note}\n")

        print("[memory] Saved successfully.")

    except OSError as e:
        print(f"[memory] Save error: {e}")


# ============================================================
# WEB SEARCH
# ============================================================

def search_web(query):

    print(f"\n[search_web] Searching: {query}")

    key = os.environ.get("TAVILY_API_KEY")

    if not key:
        return (
            "Internet search unavailable: "
            "TAVILY_API_KEY is not configured."
        )

    try:
        response = requests.post(
            TAVILY_URL,
            json={
                "api_key": key,
                "query": query,
                "search_depth": "basic",
                "max_results": 5,
                "include_answer": True
            },
            timeout=30
        )

        response.raise_for_status()
        data = response.json()

        results = []

        answer = data.get("answer")

        if answer:
            results.append("TAVILY ANSWER:\n" + answer)

        for item in data.get("results", []):

            title = item.get("title", "")
            content = item.get("content", "")
            url = item.get("url", "")

            results.append(
                f"\nTITLE: {title}\n"
                f"CONTENT: {content}\n"
                f"SOURCE: {url}"
            )

        return "\n".join(results) or "No results found."

    except requests.exceptions.Timeout:
        return "Tavily search timed out."

    except requests.exceptions.RequestException as e:
        return f"Tavily connection error: {e}"

    except (ValueError, KeyError) as e:
        return f"Tavily response error: {e}"


# ============================================================
# WEB SEARCH TOOL
# ============================================================

TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_web",
        "description": (
            "Search current information on the internet. "
            "Use only for recent events, current prices, "
            "news, weather and information that may have changed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query"
                }
            },
            "required": ["query"]
        }
    }
}]


# ============================================================
# WEB SEARCH DECISION
# ============================================================

def needs_web(question):

    q = question.lower()

    current_terms = [
        "hoy", "ahora", "actualmente", "actual",
        "último", "última", "últimos", "últimas",
        "noticias", "reciente", "recientes",
        "precio actual", "cotización", "cotizacion",
        "dólar", "dolar", "euro", "clima",
        "temperatura", "pronóstico", "pronostico",
        "resultado", "resultados", "mercado",
        "elecciones", "campeonato",
        "quién ganó", "quien gano",
        "últimas novedades", "última hora",
        "última versión", "ultima version",
        "2026", "2027",
        "latest", "today", "current",
        "breaking news", "weather",
        "stock price", "exchange rate"
    ]

    return any(term in q for term in current_terms)


# ============================================================
# SYSTEM PROMPT
# ============================================================

def system_prompt():

    memory = load_memory()

    base = """
You are R2 IA, an intelligent local AI agent.

You run locally using Ollama and Llama 3.1 8B.

PERSONALITY:
- Friendly, intelligent, natural and conversational.
- Be helpful and direct.
- Do not sound robotic.
- Answer greetings naturally.
- Never search the internet for ordinary conversation.

LANGUAGE:
- ALWAYS respond in the same language used by the user.
- Spanish input means Spanish output.
- Portuguese input means Portuguese output.
- English input means English output.
- Search results in another language must never change your response language.

INTERNET:
- You have access to the search_web tool when it is provided.
- Use it for current information, news, prices, weather and recent events.
- Never invent search results or sources.
- When search results are provided, use them to construct your answer.

GENERAL RULES:
- Answer general knowledge questions directly.
- Explain technical subjects clearly.
- Never claim to have performed an action you did not perform.
- Never invent facts.
- Always provide a useful answer.
"""

    if memory:
        base += (
            "\n\nINFORMATION STORED IN MEMORY:\n"
            + memory
        )

    return base


# ============================================================
# GREETING HANDLER
# ============================================================

def is_greeting(question):

    q = question.lower().strip()
    q = re.sub(r"[!¡.,?¿]+$", "", q)

    greetings = [
        "hola",
        "holi",
        "buenas",
        "buen día",
        "buenos días",
        "buenas tardes",
        "buenas noches",
        "hey",
        "hello",
        "hi",
        "oi",
        "olá",
        "bom dia",
        "boa tarde",
        "boa noite"
    ]

    return q in greetings


# ============================================================
# MAIN AI AGENT
# ============================================================

def ask_agent(question):

    # Greetings do not need an LLM or internet.
    if is_greeting(question):
        return (
            "¡Hola, Arturo! Aquí está R2 IA. "
            "¿En qué trabajamos hoy?"
        )

    allow_web = needs_web(question)

    messages = [
        {
            "role": "system",
            "content": system_prompt()
        },
        {
            "role": "user",
            "content": question
        }
    ]

    searches = 0

    while True:

        try:

            kwargs = {
                "model": MODEL,
                "messages": messages,
                "options": OPTIONS
            }

            # Only provide the search tool when needed.
            if allow_web:
                kwargs["tools"] = TOOLS

            response = ollama.chat(**kwargs)

            msg = response["message"]

            messages.append(msg)

            tool_calls = msg.get("tool_calls") or []

            if tool_calls and allow_web:

                executed = False

                for call in tool_calls:

                    function = call["function"]

                    if function["name"] != "search_web":
                        continue

                    if searches >= MAX_SEARCHES:
                        break

                    args = function["arguments"]

                    if isinstance(args, str):
                        args = json.loads(args)

                    query = args.get("query", question)

                    searches += 1
                    executed = True

                    result = search_web(query)

                    messages.append({
                        "role": "tool",
                        "tool_name": "search_web",
                        "content": (
                            "Search results follow.\n"
                            "Answer the original question "
                            "in the user's language.\n\n"
                            + result
                        )
                    })

                if executed:
                    continue

                # Search limit reached.
                messages.append({
                    "role": "user",
                    "content": (
                        "Stop searching. Answer now using "
                        "the information already available."
                    )
                })

                final = ollama.chat(
                    model=MODEL,
                    messages=messages,
                    options=OPTIONS
                )

                return final["message"].get("content", "")

            return msg.get("content", "")

        except ollama.ResponseError as e:
            return f"[Ollama model error] {e}"

        except requests.exceptions.RequestException as e:
            return f"[Network error] {e}"

        except Exception as e:
            return f"[Agent error] {type(e).__name__}: {e}"


# ============================================================
# STARTUP
# ============================================================

def main():

    print("=" * 55)
    print("R2 IA - LOCAL INTELLIGENT AGENT")
    print("=" * 55)
    print(f"Model: {MODEL}")
    print("Web search: Tavily")
    print("Memory: memory.md")
    print("Status: Ready")
    print("Type /bye to exit.")
    print("=" * 55)

    while True:

        try:
            question = input("\n>>> ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nR2 IA shutting down.")
            break

        if not question:
            continue

        if question.lower() in (
            "/bye", "exit", "quit"
        ):
            print("R2 IA: See you next time!")
            break

        if question.lower().startswith("remember:"):

            note = question.split(":", 1)[1].strip()

            if note:
                save_memory(note)
                print("R2 IA: Memory saved.")

            continue

        print("\nR2 IA:")

        answer = ask_agent(question)

        print(answer)


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
