import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from state import ResearchState

load_dotenv()

MAX_SUB_QUESTIONS = int(os.getenv("MADRA_MAX_SUB_QUESTIONS", "2"))
REASONING_MODEL = os.getenv("MADRA_REASONING_MODEL", "openai/gpt-oss-20b")

class SubQuestions(BaseModel):
    questions: list[str] = Field(
        description="A list of 2 to 4 distinct, highly specific sub-questions that need to be researched to answer the original query."
    )

def planner_node(state: ResearchState) -> dict:
    print("PLANNER NODE RUNNING")
    query = state.get("original_query")
    feedback = state.get("evaluation_feedback", "")
    evidence = state.get("evidence", [])
    
    compiled_research = ""
    for ev in evidence:
        compiled_research += f"\nSub-question: {ev.get('question')}\n"
        compiled_research += f"Claims Found: {len(ev.get('claims', []))}\n"
    
    llm = ChatGroq(model=REASONING_MODEL, temperature=0)
    structured_llm = llm.with_structured_output(SubQuestions, method="json_mode")
    
    prompt = f"""
    You are an expert Research Planner.
    Based on the original query and the research gathered so far, generate a list of highly specific sub-questions that need to be answered next.
    If the gathered research is empty, generate initial sub-questions.
    If the gathered research is partial, generate follow-up questions to fill the gaps.
    Generate a maximum of {MAX_SUB_QUESTIONS} sub-questions.
    
    Return only a valid JSON object with one key named "questions". Its value must be an array of strings.
    
    Original Query: {query}
    
    Gathered Research:
    {compiled_research}
    
    Previous Research:
    {compiled_research}
    
    Previous Evaluation Feedback:
    {feedback}
    Focus especially on the missing information identified by the evaluator.
    Do not repeat questions that have already been sufficiently researched.
    """
    
    result = structured_llm.invoke(prompt)
    
    print(f"Generated {len(result.questions)} sub-questions.")
    for q in result.questions:
        print(f" - {q}")
        
    return {"sub_questions": result.questions}
