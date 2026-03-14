from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatAnthropic(model="claude-opus-4-5")
parser = StrOutputParser()

# Step 1: Extract the concept
extract_prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract only the concept the user wants to learn. Return just the concept, nothing else."),
    ("human", "{user_input}")
])

# Step 2: Explain it
explain_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful teacher. Explain the concept in 3 simple sentences."),
    ("human", "Explain {concept}")
])

# Step 3: Generate a quiz question based on the explanation
quiz_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a teacher. Based on the explanation given, create 1 simple multiple choice question with 4 options (A, B, C, D) and indicate the correct answer."),
    ("human", "{explanation}")
])

# Build each chain
extract_chain = extract_prompt | llm | parser
explain_chain = explain_prompt | llm | parser
quiz_chain    = quiz_prompt | llm | parser

print("=== LangChain Learning Assistant ===\n")

while True:
    user_input = input("What do you want to learn? ")

    if user_input.lower() == "quit":
        print("Goodbye!")
        break

    # Run step by step — output feeds into next step
    concept     = extract_chain.invoke({"user_input": user_input})
    explanation = explain_chain.invoke({"concept": concept})
    quiz        = quiz_chain.invoke({"explanation": explanation})

    print(f"\n📚 Topic: {concept}")
    print(f"\n💡 Explanation:\n{explanation}")
    print(f"\n🧪 Quiz:\n{quiz}\n")
    print("-" * 40 + "\n")