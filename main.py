import sys

from rag import RAG


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage : python main.py data   (ou python main.py data/mon_document.pdf)")

    rag = RAG()
    rag.build_index(sys.argv[1])
    print("Index prêt. Pose tes questions (Ctrl+C pour quitter).")

    while True:
        question = input("\nQuestion : ").strip()
        if not question:
            continue
        try:
            print("\n" + rag.ask(question))
        except Exception as e:
            print(f"\nErreur : {e}")


if __name__ == "__main__":
    main()