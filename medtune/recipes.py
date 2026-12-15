"""Solution templates: ready-made starting points for common healthcare use cases."""

RECIPES = {
    "Hospital protocol assistant": dict(
        summary="Answers staff questions about your hospital's own protocols, SOPs and formulary.",
        public={"medquad": 2000, "medmcqa": 2000},
        evals=["medmcqa", "medqa"],
        system=("You are the clinical protocol assistant for our hospital. Answer staff questions using our "
                "protocols. Be precise about doses, thresholds and escalation steps, and say clearly when a question "
                "is not covered by the protocol."),
        model="Qwen/Qwen2.5-1.5B-Instruct",
        yours="Upload your protocols as question → answer pairs (format 1), the protocol documents themselves "
              "(format 5), and 50+ test questions written by your clinicians (format 4)."),
    "Patient education & FAQ": dict(
        summary="Explains conditions, medicines and care instructions to patients in plain language.",
        public={"medquad": 5000, "chatdoctor": 3000},
        evals=["medqa"],
        system=("You explain health information to patients in simple, friendly language (8th-grade reading level). "
                "Never diagnose. Always say when to see a doctor urgently, and encourage following the treating "
                "doctor's advice."),
        model="Qwen/Qwen2.5-1.5B-Instruct",
        yours="Upload your patient leaflets and FAQ pages as question → answer pairs, written in the tone you want, "
              "and run the built-in safety check in 5 · Review before use."),
    "Medical exam tutor (NEET-PG / USMLE)": dict(
        summary="Answers and explains exam-style questions for students and residents.",
        public={"medmcqa": 20000, "medqa": 5000, "flashcards": 5000},
        evals=["medmcqa", "medqa"],
        system=("You are a medical exam tutor. Give the correct answer first, then explain the reasoning briefly and "
                "why the other options are wrong."),
        model="Qwen/Qwen2.5-3B-Instruct",
        yours="Add your institute's question bank with explanations (format 1), and hold out a mock test (format 4)."),
    "Clinical documentation assistant": dict(
        summary="Drafts discharge summaries, referral letters and structured notes from clinical text.",
        public={"medquad": 1000, "pubmedqa": 1000},
        evals=["medqa"],
        system=("You are a clinical documentation assistant. Use only information in the source note. Never add "
                "diagnoses, drugs, doses or results that are not there. Keep the requested structure."),
        model="Qwen/Qwen2.5-3B-Instruct",
        yours="The task examples matter most: 200-500 de-identified note → summary pairs (format 2). Pair the model "
              "with the clinical NLP pipeline (tab 7) to check every output against the note."),
    "Insurance pre-authorisation & claims": dict(
        summary="Drafts medical-necessity justifications and checks claims documentation.",
        public={"medquad": 1000, "medmcqa": 1000},
        evals=["medqa"],
        system=("You draft insurance pre-authorisation and claims text. State the diagnosis, supporting findings, "
                "planned treatment and why it is necessary now, using only the documents provided. Flag missing "
                "documents that commonly lead to denial."),
        model="Qwen/Qwen2.5-3B-Instruct",
        yours="Upload past approved justifications as task examples (format 2): clinical summary → letter. "
              "Include examples where the right output is a list of missing documents."),
    "Biomedical research Q&A": dict(
        summary="Answers research questions from study abstracts with yes / no / maybe and reasoning.",
        public={"pubmedqa": 10000},
        evals=["pubmedqa"],
        system="You answer biomedical research questions from the given study context, then explain your reasoning.",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        yours="Add question → answer pairs from your own literature reviews if you have them."),
}
