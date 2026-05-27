## start
import os
from fastapi import FastAPI
from pydantic import BaseModel
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

app = FastAPI()

# 1. Configuration: Initialize the Groq client via OpenAI-compatible interface
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelInfo # Correct import location
#from autogen_ext.models.openai import OpenAIChatCompletionClient, ModelInfo # Import ModelInfo

# Initialize the client with model_info
# Initialize the client with model_info
client = OpenAIChatCompletionClient(
    model="llama-3.3-70b-versatile",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    model_info=ModelInfo(
        family="unknown",           # Add this required field
        function_calling=True,
        json_output=True,
        vision=False,
        strict=True,
        tokens_per_context=128000, 
    )
)

# Initialize the agent
agent = AssistantAgent(
    name="groq_assistant", 
    model_client=client,
    system_message="You are a helpful assistant powered by Groq."
)

# 2. Define the Request Schema
class ChatRequest(BaseModel):
    message: str

# 3. Create the API Endpoint
@app.post("/chat")
#@app.get("/chat")
async def chat_endpoint(request: ChatRequest):
    # Execute the agent workflow
    result = await agent.run(task=request.message)
    # Return the last message content
    return {"response": result.messages[-1].content}

# To run: uvicorn main:app --reload
## End
