"""
Exp 03: Real agent. Local Qwen + search_web tool via Tavily.
Interactive chat: you ask, the model decides when to search.
The model requests, your code executes, the loop repeats until break.
Max 3 searches per question, so the loop can never spin forever.
Type /bye to exit.
"""
import json
import os
import ollama
import requests

MODEL = "qwen2.5-coder:7b"
OPTIONS = {"temperature": 0.2}

def search_web(query: str) -> str:
    print(f"   [search_web] searching: {query!r}")
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        return "Missing TAVILY_API_KEY environment variable in this session."
    r = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": key,
            "query": query,
            "search_depth": "basic",
            "max_results": 5,
            "include_answer": True,
        },
        timeout=20,
    )
    data = r.json()
    text = data.get("answer") or ""
    for res in data.get("results", []):
        text += f"\n- {res.get('title', '')}: {res.get('content', '')}"
    return text or "No results from Tavily."

tools = [{
    "type": "function",
    "function": {
        "name": "search_web",
        "description": "Searches current information on the internet. Use it before stating recent facts or anything you do not know.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Text to search"}
            },
            "required": ["query"],
        },
    },
}]

def call_in_text(content: str):
    """If the model wrote the call as JSON text, rescue it."""
    try:
        data = json.loads(content.strip())
    except (json.JSONDecodeError, AttributeError):
        return None
    if isinstance(data, dict) and data.get("name") == "search_web":
        return data.get("arguments", {}).get("query")
    return None

def ask_agent(messages: list) -> str:
    """One question in, one final answer out. Max 3 searches."""
    searches = 0
    while True:
        response = ollama.chat(
            model=MODEL,
            messages=messages,
            tools=tools,
            options=OPTIONS,
        )
        msg = response["message"]
        messages.append(msg)

        if msg.get("tool_calls") and searches < 3:
            searches += 1
            for call in msg["tool_calls"]:
                args = call["function"]["arguments"]
                result = search_web(args["query"])
                messages.append({"role": "tool", "content": result})
            continue

        query = call_in_text(msg.get("content", ""))
        if query and searches < 3:
            searches += 1
            result = search_web(query)
            messages.append({"role": "tool", "content": result})
            continue

        if msg.get("tool_calls") or query:
            messages.append({"role": "user", "content": "Answer now with the data you already have. Do not search again."})
            final = ollama.chat(model=MODEL, messages=messages, options=OPTIONS)
            return final["message"]["content"]

        return msg["content"]

messages = [
    {"role": "system", "content": (
        "You are R2 IA, a technical assistant running locally. "
        "You DO have internet access through the search_web tool. "
        "Never say you cannot access the internet or real-time information. "
        "If the question is about current events, news, prices, weather or anything recent, "
        "you MUST call search_web before answering. "
        "Do not announce that you will search. Just call the tool. "
        "After searching, answer using the results and name the sources. "
        "Do not invent data. Answer in the language the user writes in."
    )},
]

print("R2 IA ready. Ask anything. Type /bye to exit.")
while True:
    question = input("\n>>> ").strip()
    if question.lower() in ("/bye", "exit", "quit"):
        print("Bye.")
        break
    if not question:
        continue
    messages.append({"role": "user", "content": question})
    answer = ask_agent(messages)
    print(answer)