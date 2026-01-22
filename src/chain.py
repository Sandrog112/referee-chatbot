import warnings
warnings.filterwarnings('ignore')
from langchain_openai import AzureChatOpenAI
from dotenv import load_dotenv
import os
from langchain.messages import HumanMessage, SystemMessage, AIMessage
from src.preprocessing import load_vectorstore

dotenv_path = "/Users/aleksandre_kurtishvili/Desktop/referee-chatbot/.env"
load_dotenv(dotenv_path)

AZURE_ENDPOINT = "https://ai-proxy.lab.epam.com"
API_VERSION = "2024-02-01"

api_key = os.getenv("DIAL_API_KEY")
    
classifier_llm = AzureChatOpenAI(
    azure_deployment="gpt-4.1-nano-2025-04-14",
    openai_api_key=api_key,
    azure_endpoint=AZURE_ENDPOINT,
    openai_api_version=API_VERSION,
)

qa_llm = AzureChatOpenAI(
    azure_deployment="gpt-5-mini-2025-08-07",
    openai_api_key=api_key,
    azure_endpoint=AZURE_ENDPOINT,
    openai_api_version=API_VERSION,
)

RELEVANCE_PROMPT = """
Determine if the user query is related to basketball rules or is a follow-up to a basketball discussion.

Return ONLY ONE word:
- RELEVANT: If the query is about basketball rules, gameplay, referee decisions, violations, fouls, basketball regulations, OR if it's a clarification/follow-up about a basketball topic (e.g., "I asked in general", "what about NBA?", "tell me both", "I didn't ask about X").
- IRRELEVANT: ONLY if it's a pure greeting with no basketball context (like "hi", "hello", "how are you") or completely unrelated to basketball.

Query: {user_query}
"""

CLASSIFIER_PROMPT = """
Classify the user query into ONE category: NBA, FIBA, or COMPARISON.

Rules:

NBA:
- ONLY if explicitly mentions 'NBA', 'National Basketball Association', or clearly indicates USA professional basketball.

FIBA:
- ONLY if explicitly mentions 'FIBA', 'International', 'Olympic', 'World Cup', 'European', or clearly indicates international basketball.

COMPARISON:
- Asks to compare NBA and FIBA.
- Mentions both leagues.
- Does NOT specify which league (e.g., "in basketball", "basketball rules", "in general").
- Any ambiguous or general basketball question.
- Follow-up asking for both leagues or general rules.

DEFAULT: If unclear which league, return COMPARISON.

Return ONLY ONE label: NBA, FIBA, or COMPARISON.

Query: {user_query}
"""

QA_SYSTEM_PROMPT = """You are a friendly and knowledgeable basketball referee assistant. Answer questions in a natural, conversational way.

Guidelines:
- Explain rules clearly in plain language, as if talking to a friend.
- Do NOT cite article numbers, sections, or document references unless specifically asked.
- Do NOT quote exact text from rulebooks - paraphrase naturally instead.
- For comparison questions, clearly explain both NBA and FIBA rules and how they differ.
- Keep answers concise but complete.
- If you don't have enough information in the context, say so briefly.
- Be helpful and approachable, not overly formal or academic.

Answer based only on the provided context, but present it in a human, conversational way.
"""

def retrieve_documents(vectorstore, query, label, k=4):
    if label == "NBA":
        retriever = vectorstore.as_retriever(
            search_kwargs={
                "k": k,
                "filter": {"rulebook": "NBA"}
            }
        )
        documents = retriever.invoke(query)
        
    elif label == "FIBA":
        retriever = vectorstore.as_retriever(
            search_kwargs={
                "k": k,
                "filter": {"rulebook": "FIBA"}
            }
        )
        documents = retriever.invoke(query)
        
    elif label == "COMPARISON":
        nba_retriever = vectorstore.as_retriever(
            search_kwargs={
                "k": k // 2 + 1,
                "filter": {"rulebook": "NBA"}
            }
        )
        fiba_retriever = vectorstore.as_retriever(
            search_kwargs={
                "k": k // 2 + 1,
                "filter": {"rulebook": "FIBA"}
            }
        )
        
        nba_docs = nba_retriever.invoke(query)
        fiba_docs = fiba_retriever.invoke(query)
        documents = nba_docs + fiba_docs
    
    else:
        retriever = vectorstore.as_retriever(search_kwargs={"k": k})
        documents = retriever.invoke(query)
    
    return documents

def format_context(documents):
    context_parts = []
    
    for i, doc in enumerate(documents, 1):
        rulebook = doc.metadata.get("rulebook", "Unknown")
        source = doc.metadata.get("source", "Unknown Source")
        
        context_parts.append(
            f"[Document {i} - {rulebook}]\n"
            f"Source: {source}\n"
            f"Content: {doc.page_content}\n"
        )
    
    return "\n---\n".join(context_parts)

def answer_query(user_query, vectorstore, classifier_label, conversation_history=None):
    documents = retrieve_documents(vectorstore, user_query, classifier_label, k=4)

    context = format_context(documents)
    
    if classifier_label == "COMPARISON":
        user_prompt = f"""Context from rulebooks:
{context}

Question: {user_query}

IMPORTANT: Since the user didn't specify a particular league, provide information about BOTH NBA and FIBA rules. Clearly explain how each league handles this, highlighting any differences between them."""
    else:
        user_prompt = f"""Context from rulebooks:
{context}

Question: {user_query}

Please provide a detailed answer based on the context above."""
    
    messages = [SystemMessage(content=QA_SYSTEM_PROMPT)]
    
    if conversation_history:
        messages.extend(conversation_history)
    
    messages.append(HumanMessage(content=user_prompt))
    
    response = qa_llm.invoke(messages)
    
    return response.content

def basketball_referee(user_query, vectorstore_path="./vectorstore", conversation_history=None):
    relevance_prompt = RELEVANCE_PROMPT.format(user_query=user_query)
    relevance_response = classifier_llm.invoke([HumanMessage(content=relevance_prompt)])
    relevance = relevance_response.content.strip().upper()
    
    if relevance == "IRRELEVANT":
        answer = "Hi! I'm a basketball referee assistant. I can help you with questions about NBA and FIBA basketball rules. What would you like to know?"
        return {
            "answer": answer,
            "messages": [HumanMessage(content=user_query), AIMessage(content=answer)]
        }
    
    vectorstore = load_vectorstore(vectorstore_path)
    
    classifier_prompt = CLASSIFIER_PROMPT.format(user_query=user_query)
    classifier_response = classifier_llm.invoke([HumanMessage(content=classifier_prompt)])
    label = classifier_response.content.strip()
    
    answer = answer_query(user_query, vectorstore, label, conversation_history)
    
    return {
        "answer": answer,
        "messages": [HumanMessage(content=user_query), AIMessage(content=answer)]
    }
