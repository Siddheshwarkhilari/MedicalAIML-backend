# health_agent.py

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

# ================================================================
# 1️⃣ Define the Homely Remedy Tool
# ================================================================
@tool
def homely_remedy_tool(symptom: str) -> str:
    """
    This tool provides **homely and natural remedies** for common symptoms.
    
    It should use general health and wellness knowledge to suggest
    safe, natural home treatments — like teas, rest, hydration, etc.

    The 'symptom' input describes what the patient feels (e.g., "cold", "headache", "sore throat").

    The output should be a long, descriptive, empathetic, and actionable advice 
    that could be followed at home. (e.g., "Drink warm ginger tea with honey and rest well.")
    If the advice involves multiple action items, provide them in tabular format.
    """
    # The logic will not be hardcoded — the LLM will handle reasoning.
    return f"Provide a homely remedy suggestion for the symptom: {symptom}"

# ================================================================
# 2️⃣ Initialize the Groq Model
# ================================================================
# You are using Groq model via your API key openly.
GROQ_API_KEY = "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"

llm = ChatGroq(
    model="llama-3.1-8b-instant",  # other options: "mixtral-8x7b"
    groq_api_key=GROQ_API_KEY
)

# ================================================================
# 3️⃣ Create the Agent
# ================================================================
prompt = (
    "You are a kind and reliable Health Assistant. "
    "If the user mentions symptoms or asks for home remedies, "
    "use the `homely_remedy_tool` to provide safe, empathetic, and evidence-informed suggestions. "
    "If the user asks general health questions, reply conversationally. "
    "Always speak politely and in a caring tone."
)

health_agent = create_react_agent(
    model=llm,
    tools=[homely_remedy_tool],
    prompt=prompt
)

# ================================================================
# 4️⃣ Setup FastAPI App with CORS
# ================================================================
app = FastAPI(title="Health Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5000", "http://localhost:5173"],  # For production, replace with your React frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================================================================
# 5️⃣ Define Request Body
# ================================================================
class Query(BaseModel):
    question: str

# ================================================================
# 6️⃣ Define the /ask Endpoint
# ================================================================
@app.post("/ask")
async def ask_agent(query: Query):
    """Invoke the health agent and return the model's response."""
    try:
        result = health_agent.invoke({"messages": [HumanMessage(content=query.question)]})

        # LangGraph's return type may vary; extract safely
        if isinstance(result, dict) and "messages" in result:
            answer = result["messages"][-1].content
        else:
            answer = str(result)

        return {"answer": answer}

    except Exception as e:
        return {"error": str(e)}

# ================================================================
# 7️⃣ Optional: Local Run for Debug
# ================================================================
if __name__ == "__main__":
    import asyncio
    from hypercorn.config import Config
    from hypercorn.asyncio import serve

    config = Config()
    config.bind = ["0.0.0.0:8000"]

    print("🚀 Starting Health Agent API on http://localhost:8000 ...")
    asyncio.run(serve(app, config))
