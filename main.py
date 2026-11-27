"""Interactive CLI for School & Campus Operations RAG with LM Studio."""

import os
import sys
import argparse
from src.rag_engine import SchoolCampusRAG


def display_result(res: dict):
    print("\n-----------------------------------------------------------------")
    print(f"[A] Official Response:\n{res['answer']}")
    print("-----------------------------------------------------------------")
    print("[*] Official Citations & Sources:")
    for idx, c in enumerate(res["citations"], 1):
        print(f"    {idx}. [{c['file_type'].upper()}] {c['reference']}")
        print(f"       Dept: {c['department']} | Grade: {c['grade_level']} | Score: {c['similarity']}")
    print("-----------------------------------------------------------------\n")


def main():
    parser = argparse.ArgumentParser(description="School & Campus Operations RAG Assistant")
    parser.add_argument("question", nargs="*", help="Direct question to ask")
    parser.add_argument("--dept", type=str, default=None, help="Filter by department (Finance/Admin, Academics, Health & Safety, Student Welfare)")
    parser.add_argument("--grade", type=str, default=None, help="Filter by grade level (Primary, Middle, High School)")
    args = parser.parse_args()

    base_dir = os.path.dirname(__file__)
    kb_dir = os.path.join(base_dir, "knowledge_base")

    print("=================================================================")
    print("      GREENFIELD ACADEMY - CAMPUS OPERATIONS RAG ASSISTANT       ")
    print("=================================================================")

    rag = SchoolCampusRAG(kb_dir=kb_dir)

    # Count by format
    format_counts = {}
    for c in rag.chunks:
        ft = c["file_type"]
        format_counts[ft] = format_counts.get(ft, 0) + 1

    print(f"[*] Ingested Multi-Format Documents from: ./knowledge_base")
    for ft, count in format_counts.items():
        print(f"    • {ft.upper()}: {count} chunks")
    print(f"[*] Total Indexed Chunks:    {len(rag.chunks)}")
    print(f"[*] Active Chat Model:       {rag.chat_model}")
    print(f"[*] Active Embedding Model:  {rag.embedding_model}")
    print("=================================================================")

    # 1. Direct CLI query mode
    if args.question:
        full_q = " ".join(args.question)
        print(f"\n[?] Question: {full_q}")
        if args.dept or args.grade:
            print(f"[*] Active Filters -> Dept: {args.dept or 'All'} | Grade: {args.grade or 'All'}")
        res = rag.query(full_q, department=args.dept, grade_level=args.grade)
        display_result(res)
        return

    # 2. Interactive Loop
    dept_filter = None
    grade_filter = None

    print("\nAsk any campus question (or type 'help', 'sample', 'exit'):")
    print("Commands: /dept <name> | /grade <level> | /reset | exit\n")

    while True:
        try:
            status_tag = ""
            if dept_filter or grade_filter:
                status_tag = f"[{dept_filter or 'All Depts'} | {grade_filter or 'All Grades'}] "

            user_input = input(f"{status_tag}Ask > ").strip()
            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit", "q"]:
                print("\nExiting Campus RAG Assistant. Have a great day!")
                break

            if user_input.startswith("/dept"):
                parts = user_input.split(maxsplit=1)
                dept_filter = parts[1].strip() if len(parts) > 1 and parts[1].strip().lower() != "all" else None
                print(f"[*] Department filter updated to: {dept_filter or 'All'}")
                continue

            if user_input.startswith("/grade"):
                parts = user_input.split(maxsplit=1)
                grade_filter = parts[1].strip() if len(parts) > 1 and parts[1].strip().lower() != "all" else None
                print(f"[*] Grade filter updated to: {grade_filter or 'All'}")
                continue

            if user_input in ["/reset", "reset"]:
                dept_filter = None
                grade_filter = None
                print("[*] All metadata filters cleared.")
                continue

            if user_input.lower() in ["sample", "help"]:
                print("\nRecommended questions to test:")
                print("  • PDF Test:      What is the emergency evacuation protocol during a fire alarm?")
                print("  • PDF Test:      What is the rule for medication administration in the infirmary?")
                print("  • CSV Test:      What is the total fee payable for High School Grades 9-10 Term 1?")
                print("  • Text Test:     What is the minimum aggregate score to pass and qualify for retest?")
                print("  • Markdown Test: What happens if a high school student is caught using a phone in lab?")
                print("  • Filter Test:   Type '/dept Finance' then ask 'When is the term fee due?'")
                print("  • Anti-Halluc.:  Can students bring pet dogs to campus on Wednesdays?\n")
                continue

            print(f"\n[?] Question: {user_input}")
            print("[*] Searching multi-format knowledge base with metadata filters...")
            res = rag.query(user_input, department=dept_filter, grade_level=grade_filter, top_k=2)
            display_result(res)

        except (KeyboardInterrupt, EOFError):
            print("\nExiting Campus RAG Assistant. Goodbye!")
            break


if __name__ == "__main__":
    main()
