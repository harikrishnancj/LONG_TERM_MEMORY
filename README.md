# Long Term Memory with LangGraph and Ollama

This project implements a robust Long-Term Memory (LTM) system using **LangGraph** and **Ollama**. It enables AI agents to maintain persistent user profiles by extracting and storing atomic facts during conversations.

## Core Components

### 1. Structured Data Models (Pydantic)
The system uses Pydantic nodes to ensure the LLM returns valid, parseable JSON.

- **`MemoryItem`**: Represents a single atomic fact.
  - `text`: Short sentence describing a fact (e.g., "User likes Python").
  - `is_new`: Boolean flag used during extraction to determine if the fact exists in the store.
- **`MemoryDecision`**: The root extraction object.
  - `should_write`: Boolean indicating if any memories were extracted.
  - `memories`: A list of strings or `MemoryItem` objects.

### 2. Memory Extraction Logic
The extraction happens in a dedicated LangGraph node (`remember_only_node` or `chat_creates_memory_node`).

1. **Context Loading**: The node retrieves existing memories from the `InMemoryStore` for the specific `user_id`.
2. **LLM Invocation**: The LLM is provided with the conversation history and the existing memories. It is tasked to extract ONLY new, stable information.
3. **Structured Output**: By using `.with_structured_output(MemoryDecision)` and `format="json"`, we guarantee the LLM response is a valid JSON dictionary rather than a list or plain text.

### 3. De-duplication Strategy
To prevent duplicate memories (e.g., the user saying "I like Python" multiple times):
- The system prompts the LLM to compare extracted facts with "Current User Details".
- The LLM marks items with `is_new: false` if they are already known.
- The Python logic only calls `store.put()` for items where `is_new` is `True`.

## Project Structure

- `LTM_creating_memory_only.ipynb`: The primary workbook documenting the extraction and structured output setup.
- `LTM_only_memoryreading.ipynb`: Demonstrates how to search and filter memories in the store.
- `LTM_merged.ipynb`: An optimized combined flow using deduplication.

## Requirements

- **Python 3.10+**
- **LangGraph**: `pip install langgraph`
- **LangChain Ollama**: `pip install langchain-ollama`
- **Ollama**: Ensure the `nemotron-3-nano:30b-cloud` (or comparable) model is available.

## Setup & Running

1. **Initialize Environment**:
   ```bash
   pip install -U langgraph langchain-ollama pydantic
   ```
2. **Configure Ollama**: Ensure your Ollama server is running.
3. **Execution**: Open `LTM_creating_memory_only.ipynb` and run the cells. The graph will process messages and update the `InMemoryStore`.

## Visualization
You can visualize the LangGraph workflow by calling `graph.get_graph().print_ascii()` or displaying the graph object in a notebook cell.
