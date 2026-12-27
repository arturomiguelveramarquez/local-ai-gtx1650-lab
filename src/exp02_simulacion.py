"""
Simulación del bucle de un agente, SIN Ollama y SIN internet.

La idea: ver la lógica sola. Aquí un "modelo falso" hace el papel del Qwen:
primero pide buscar, después responde con lo que la búsqueda le trajo.

Corre con:  python simulacion_sin_ia.py
No instala nada. No toca la red.
"""

# ---------------------------------------------------------------------------
# PIEZA 1: la función real. En el código de verdad, esto sale a internet.
# Aquí devuelve un texto fijo para poder ver el flujo sin red.
# Una función es una receta con nombre: entra un dato, sale un dato.
# ---------------------------------------------------------------------------
def buscar_web(consulta: str) -> str:
    print(f"   [buscar_web] me pidieron buscar: {consulta!r}")
    return "Dato encontrado: el ejemplo funciona sin internet."


# ---------------------------------------------------------------------------
# PIEZA 2: el modelo falso. Recibe la lista de mensajes y decide.
# Si todavía no hay un resultado de búsqueda en la lista, pide la herramienta.
# Si ya lo hay, responde texto final. Eso es todo lo que hace un agente.
# ---------------------------------------------------------------------------
def modelo_falso(mensajes: list) -> dict:
    ya_busco = any(m["role"] == "tool" for m in mensajes)
    if not ya_busco:
        # No responde: PIDE usar la herramienta, con la consulta que él formula.
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "buscar_web",
                              "arguments": {"consulta": "qué pasó esta semana"}}}
            ],
        }
    # Ya tiene el dato: ahora sí responde.
    dato = [m["content"] for m in mensajes if m["role"] == "tool"][0]
    return {"role": "assistant", "content": f"Respuesta final usando: {dato}"}


# ---------------------------------------------------------------------------
# PIEZA 3: la conversación es solo una lista de diccionarios.
# Cada diccionario tiene "role" (quién habla) y "content" (qué dice).
# ---------------------------------------------------------------------------
mensajes = [
    {"role": "system", "content": "Antes de afirmar algo actual, usa buscar_web."},
    {"role": "user", "content": "¿Qué pasó esta semana?"},
]

# ---------------------------------------------------------------------------
# PIEZA 4: el bucle. while True = "repite hasta que yo te diga basta".
# El basta es el break. Sin break, esto giraría para siempre.
# ---------------------------------------------------------------------------
vuelta = 0
while True:
    vuelta += 1
    print(f"\nVuelta {vuelta} del bucle")
    msg = modelo_falso(mensajes)   # en el código real: ollama.chat(...)
    mensajes.append(msg)           # todo lo que pasa se anota en la lista

    if not msg.get("tool_calls"):
        # El modelo no pidió herramienta: es la respuesta final.
        print("El modelo respondió texto. Se acabó el bucle.")
        print(msg["content"])
        break

    # El modelo pidió herramienta: TU código la ejecuta, no él.
    for llamada in msg["tool_calls"]:
        args = llamada["function"]["arguments"]
        resultado = buscar_web(args["consulta"])
        mensajes.append({"role": "tool", "content": resultado})
        print("   [bucle] resultado anotado en mensajes; otra vuelta")

print("\n--- Así quedó la lista mensajes al final ---")
for m in mensajes:
    print(m["role"], "->", m["content"][:70])
