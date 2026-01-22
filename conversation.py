from src.chain import basketball_referee
import os

def main():
    print("=" * 60)
    print("🏀 Basketball Referee Chatbot")
    print("=" * 60)
    print("\nAsk questions about NBA or FIBA basketball rules!")
    print("Type 'quit', 'exit', or 'q' to stop.\n")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    vectorstore_path = os.path.join(script_dir, "vectorstore")
    if not os.path.exists(vectorstore_path):
        print(f"⚠️  Error: Vectorstore not found at {vectorstore_path}")
        print("Please create the vectorstore first using preprocessing.py")
        return
    
    conversation_history = []
    MAX_HISTORY = 6  
    
    while True:
        try:
            user_query = input("\n🤔 Your question: ").strip()
            
            if user_query.lower() in ['quit', 'exit', 'q', '']:
                print("\n👋 Goodbye! Thanks for using the Basketball Referee Chatbot!")
                break
            
            print("\n🔍 Processing your question...")
            result = basketball_referee(user_query, vectorstore_path, conversation_history)
            
            print("\n" + "=" * 60)
            print("📋 Answer:")
            print("=" * 60)
            print(result["answer"])
            print("=" * 60)
            
            conversation_history.extend(result["messages"])
            if len(conversation_history) > MAX_HISTORY:
                conversation_history = conversation_history[-MAX_HISTORY:]
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            print("Please try again with a different question.")

if __name__ == "__main__":
    main()
