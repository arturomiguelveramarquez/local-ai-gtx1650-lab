"""
Exp 03: Real agent. Local Qwen + search_web tool via Tavily.
The model requests, your code executes, the loop repeats until break.
Includes rescue of tool calls written as JSON text.
"""
import json
import os
import ollama
import requests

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

messages = [
    {"role": "system", "content": "You are a technical assistant. Before stating anything current or recent, use search_web. Do not invent data."},
    {"role": "user", "content": "What happened on December 22, 2026 with Clint Eastwood?"},
]

turn = 0
while True:
    turn += 1
    print(f"\nLoop turn {turn}")
    response = ollama.chat(
        model="qwen2.5-coder:7b",
        messages=messages,
        tools=tools,
    )
    msg = response["message"]
    messages.append(msg)

    if msg.get("tool_calls"):
        for call in msg["tool_calls"]:
            args = call["function"]["arguments"]
            result = search_web(args["query"])
            messages.append({"role": "tool", "content": result})
            print("   [loop] result logged; another turn")
        continue

    query = call_in_text(msg.get("content", ""))
    if query:
        print("   [loop] call rescued from text")
        result = search_web(query)
        messages.append({"role": "tool", "content": result})
        print("   [loop] result logged; another turn")
        continue

    print("The model answered with text. Loop finished.")
    print(msg["content"])
    break
