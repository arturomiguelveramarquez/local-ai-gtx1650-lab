"""
Exp 02: Agent loop simulation, WITHOUT Ollama and WITHOUT internet.
A fake model plays Qwen: first it asks to search, then it answers.
Run: python src/exp02_agent_loop_simulation.py
"""

def search_web(query: str) -> str:
    print(f"   [search_web] asked to search: {query!r}")
    return "Found data: the example works without internet."

def fake_model(messages: list) -> dict:
    already_searched = any(m["role"] == "tool" for m in messages)
    if not already_searched:
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "search_web",
                              "arguments": {"query": "what happened this week"}}}
            ],
        }
    data = [m["content"] for m in messages if m["role"] == "tool"][0]
    return {"role": "assistant", "content": f"Final answer using: {data}"}

messages = [
    {"role": "system", "content": "Before stating anything current, use search_web."},
    {"role": "user", "content": "What happened this week?"},
]

turn = 0
while True:
    turn += 1
    print(f"\nLoop turn {turn}")
    msg = fake_model(messages)
    messages.append(msg)
    if not msg.get("tool_calls"):
        print("The model answered with text. Loop finished.")
        print(msg["content"])
        break
    for call in msg["tool_calls"]:
        args = call["function"]["arguments"]
        result = search_web(args["query"])
        messages.append({"role": "tool", "content": result})
        print("   [loop] result logged in messages; another turn")

print("\n--- Final messages list ---")
for m in messages:
    print(m["role"], "->", m["content"][:70])
